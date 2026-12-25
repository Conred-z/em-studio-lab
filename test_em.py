"""Numerical and API regression checks for the EM teaching system."""
import io
import unittest

import numpy as np

from server import APIError, EMRunner, app, classification_metrics, generate_dataset, validate_config


class EMNumericalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.raw = np.vstack([
            rng.normal([-2.0, -1.0], 0.45, (70, 2)),
            rng.normal([2.0, 1.0], 0.55, (70, 2)),
        ])
        self.transform = {"offset": np.zeros(2), "scale": np.ones(2), "method": "none"}

    def test_all_covariance_types_monotonic(self):
        for kind in ("full", "tied", "diag", "spherical"):
            with self.subTest(kind=kind):
                config = validate_config({"k": 2, "covariance_type": kind, "seed": 7, "reg_covar": 1e-6}, 2)
                runner = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
                values = [runner.ll]
                for _ in range(20):
                    runner.step()
                    values.append(runner.ll)
                self.assertTrue(np.all(np.diff(values) >= -1e-8), values)
                self.assertAlmostEqual(sum(runner.weights), 1.0, places=8)
                self.assertTrue(np.all(runner.resp.sum(axis=1) - 1 < 1e-8))

    def test_single_component_matches_closed_form(self):
        config = validate_config({"k": 1, "init_method": "random", "reg_covar": 1e-10}, 2)
        runner = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
        runner.step()
        expected_cov = np.cov(self.raw.T, bias=True) + np.eye(2) * 1e-10
        np.testing.assert_allclose(runner.means[0], self.raw.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(runner.covs[0], expected_cov, atol=1e-12)
        np.testing.assert_allclose(runner.weights, [1.0])

    def test_random_and_manual_init_use_exact_regularization(self):
        for method in ("random", "manual"):
            with self.subTest(method=method):
                config = validate_config({
                    "k": 2, "init_method": method, "reg_covar": 1e-10,
                    "initial_means": self.raw[:2].tolist() if method == "manual" else None,
                }, 2)
                runner = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
                expected = np.cov(self.raw.T) + np.eye(2) * 1e-10
                np.testing.assert_allclose(runner.covs, np.repeat(expected[None, :, :], 2, axis=0), atol=1e-12)

    def test_same_seed_reproduces_trajectory(self):
        config = validate_config({"k": 3, "init_method": "random_resp", "seed": 123}, 2)
        first = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
        second = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
        first.step()
        second.step()
        self.assertEqual(first.frame()["log_likelihood"], second.frame()["log_likelihood"])
        np.testing.assert_array_equal(first.resp, second.resp)
        np.testing.assert_array_equal(first.means, second.means)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(APIError):
            validate_config({"criterion": "unknown"}, 2)
        with self.assertRaises(APIError):
            validate_config({"empty_action": "unknown"}, 2)
        with self.assertRaises(APIError):
            validate_config({"seed": -1}, 2)

    def test_classification_uses_optimal_label_alignment(self):
        predicted = np.array([0, 0, 1, 1, 2])
        truth = np.array([1, 1, 0, 0, 1])
        result = classification_metrics(predicted, truth)
        # Three clusters cannot all map injectively to two classes; the optimum is 4 / 5.
        self.assertEqual(result["correct_count"], 4)
        self.assertEqual(result["incorrect_count"], 1)
        self.assertEqual(result["accuracy"], 0.8)
        fewer_clusters = classification_metrics(np.zeros(len(truth), dtype=int), truth)
        self.assertEqual(fewer_clusters["correct_count"], 3)
        self.assertEqual(fewer_clusters["incorrect_count"], 2)
        unlabelled = classification_metrics(predicted, None)
        self.assertIsNone(unlabelled["correct_count"])
        self.assertIsNone(unlabelled["incorrect_count"])
        self.assertIsNone(unlabelled["accuracy"])

    def test_runtime_counts_compute_not_waiting(self):
        config = validate_config({"k": 2, "seed": 7}, 2)
        runner = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
        initial = runner.compute_ms
        self.assertGreater(initial, 0)
        self.assertEqual(runner.metrics()["runtime_ms"], round(initial, 1))
        runner.step()
        self.assertGreater(runner.compute_ms, initial)

    def test_empty_component_is_reinitialized_with_nonzero_weight(self):
        config = validate_config({"k": 3, "empty_action": "reinit"}, 2)
        runner = EMRunner(self.raw, self.raw, ["x", "y"], self.transform, config)
        responsibilities = np.zeros((len(self.raw), 3))
        responsibilities[:, 0] = 1.0
        weights, _, _ = runner._m_step(responsibilities)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
        self.assertTrue(np.all(weights[1:] > 0))

    def test_standardized_parameters_transform_back(self):
        offset = self.raw.mean(axis=0)
        scale = self.raw.std(axis=0)
        X = (self.raw - offset) / scale
        config = validate_config({"k": 2, "max_iter": 50}, 2)
        runner = EMRunner(X, self.raw, ["x", "y"], {"offset": offset, "scale": scale, "method": "zscore"}, config)
        while not runner.converged:
            runner.step()
        means = np.asarray(runner.frame()["means"])
        self.assertTrue(np.all(means[:, 0] > -4) and np.all(means[:, 0] < 4))


class APITests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset = generate_dataset({"preset": "three_blobs", "samples": 120, "seed": 4})

    def payload(self):
        return {"dataset_id": self.dataset["id"], "features": ["X₁", "X₂"], "preprocess": "zscore", "config": {"k": 3, "n_init": 2, "max_iter": 60}}

    def test_init_and_step(self):
        response = self.client.post("/api/em/init", json=self.payload())
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["frame"]["iteration"], 0)
        self.assertEqual(body["selected_restart"], 1)
        self.assertEqual(body["selected_seed"], 42)
        metrics = body["metrics"]
        self.assertEqual(metrics["correct_count"] + metrics["incorrect_count"], 120)
        self.assertGreaterEqual(metrics["accuracy"], 0)
        self.assertLessEqual(metrics["accuracy"], 1)
        self.assertGreaterEqual(metrics["runtime_ms"], 0)
        initial_mask = body["frame"]["correct_mask"]
        self.assertEqual(len(initial_mask), 120)
        self.assertEqual(sum(initial_mask), metrics["correct_count"])
        self.assertGreaterEqual(body["frame"]["mean_confidence"], 1 / 3)
        self.assertLessEqual(body["frame"]["mean_confidence"], 1)
        self.assertGreaterEqual(body["frame"]["mean_entropy"], 0)
        stepped = self.client.post("/api/em/step", json={"session_id": body["session_id"]})
        self.assertEqual(stepped.status_code, 200)
        stepped_body = stepped.get_json()
        self.assertEqual(stepped_body["frame"]["iteration"], 1)
        stepped_mask = stepped_body["frame"]["correct_mask"]
        self.assertEqual(len(stepped_mask), 120)
        self.assertEqual(sum(stepped_mask), stepped_body["metrics"]["correct_count"])

    def test_visible_demo_configuration(self):
        generated = self.client.post("/api/dataset/generate", json={
            "preset": "three_blobs", "samples": 360, "seed": 42, "separation": 1, "noise": 1,
        })
        self.assertEqual(generated.status_code, 200)
        dataset = generated.get_json()
        config = {
            "k": 3, "covariance_type": "full", "init_method": "random_resp", "max_iter": 100,
            "tol": 1e-3, "reg_covar": 1e-2, "seed": 11, "n_init": 1, "init_iter": 5,
            "criterion": "absolute", "empty_action": "reinit", "initial_means": None,
        }
        initialized = self.client.post("/api/em/init", json={
            "dataset_id": dataset["id"], "features": ["X₁", "X₂"], "preprocess": "none", "config": config,
        })
        self.assertEqual(initialized.status_code, 200)
        body = initialized.get_json()
        frames = [body["frame"]]
        final_metrics = body["metrics"]
        for _ in range(100):
            if frames[-1]["converged"]:
                break
            stepped = self.client.post("/api/em/step", json={"session_id": body["session_id"]})
            self.assertEqual(stepped.status_code, 200)
            stepped_body = stepped.get_json()
            frames.append(stepped_body["frame"])
            final_metrics = stepped_body["metrics"]

        self.assertTrue(frames[-1]["converged"])
        self.assertEqual(frames[-1]["stop_reason"], "达到收敛阈值")
        self.assertEqual(frames[-1]["iteration"], 27)
        self.assertEqual(len(frames), 28)
        self.assertEqual(final_metrics["correct_count"], 360)
        self.assertEqual(final_metrics["incorrect_count"], 0)
        self.assertEqual(final_metrics["accuracy"], 1.0)

        mean_path = np.asarray([frame["means"] for frame in frames])
        mean_moves = np.linalg.norm(np.diff(mean_path, axis=0).reshape(len(frames) - 1, -1), axis=1)
        self.assertGreater(mean_moves[0], 0.1)
        self.assertGreater(mean_moves.max(), 0.5)
        self.assertGreater(mean_moves.sum(), 5.0)
        likelihoods = np.asarray([frame["log_likelihood"] for frame in frames])
        self.assertTrue(np.all(np.diff(likelihoods) >= -1e-10))
        self.assertGreater(likelihoods[-1] - likelihoods[0], 0.9)
        self.assertGreater(frames[-1]["mean_confidence"] - frames[0]["mean_confidence"], 0.6)
        responsibility_change = np.abs(
            np.asarray(frames[-1]["responsibilities"]) - np.asarray(frames[0]["responsibilities"])
        ).mean()
        self.assertGreater(responsibility_change, 0.25)
        label_changes = np.sum(np.asarray(frames[-1]["labels"]) != np.asarray(frames[0]["labels"]))
        self.assertGreater(label_changes, 100)

    def test_verified_default_configuration(self):
        dataset = generate_dataset({"preset": "three_blobs", "samples": 360, "seed": 42, "separation": 1, "noise": 1})
        response = self.client.post("/api/em/run", json={
            "dataset_id": dataset["id"], "features": ["X₁", "X₂"], "preprocess": "none", "config": {},
        })
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["metrics"]["correct_count"], 360)
        self.assertEqual(body["metrics"]["incorrect_count"], 0)
        self.assertEqual(body["metrics"]["accuracy"], 1.0)
        self.assertEqual(body["frame"]["iteration"], 1)
        self.assertEqual(body["config"]["tol"], 1e-3)
        self.assertEqual(body["config"]["reg_covar"], 1e-2)
        self.assertEqual(body["config"]["n_init"], 1)
        self.assertEqual(body["config"]["init_iter"], 5)

    def test_run_and_sweep(self):
        response = self.client.post("/api/em/run", json=self.payload())
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["frame"]["converged"])
        self.assertIn("bic", body["metrics"])
        self.assertTrue(1 <= body["selected_restart"] <= body["restarts"])
        self.assertEqual(body["selected_seed"], body["config"]["seed"] + (body["selected_restart"] - 1) * 997)
        for historical_frame in body["frames"]:
            self.assertEqual(len(historical_frame["correct_mask"]), 120)
            self.assertGreaterEqual(historical_frame["mean_confidence"], 1 / 3)
        self.assertEqual(sum(body["frame"]["correct_mask"]), body["metrics"]["correct_count"])
        sweep = self.client.post("/api/em/sweep", json={**self.payload(), "max_k": 3})
        self.assertEqual(sweep.status_code, 200)
        self.assertEqual(len(sweep.get_json()["results"]), 3)

    def test_duplicate_features_and_invalid_generator_options_are_rejected(self):
        duplicate = self.client.post("/api/em/init", json={**self.payload(), "features": ["X₁", "X₁"]})
        self.assertEqual(duplicate.status_code, 400)
        invalid_noise = self.client.post("/api/dataset/generate", json={"noise": 0})
        self.assertEqual(invalid_noise.status_code, 400)
        invalid_separation = self.client.post("/api/dataset/generate", json={"separation": float("nan")})
        self.assertEqual(invalid_separation.status_code, 400)

    def test_csv_upload_autodetect(self):
        content = "name,a,b,note\n" + "\n".join(f"p{i},{i},{i % 4},ok" for i in range(20))
        response = self.client.post("/api/dataset/upload", data={"file": (io.BytesIO(content.encode()), "demo.csv")}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        uploaded = response.get_json()
        self.assertEqual(uploaded["columns"], ["a", "b"])
        self.assertEqual(uploaded["rows"], 20)
        initialized = self.client.post("/api/em/init", json={
            "dataset_id": uploaded["id"], "features": ["a", "b"], "preprocess": "none", "config": {"k": 2},
        })
        initialized_body = initialized.get_json()
        metrics = initialized_body["metrics"]
        self.assertIsNone(metrics["correct_count"])
        self.assertIsNone(metrics["incorrect_count"])
        self.assertIsNone(metrics["accuracy"])
        self.assertIsNone(initialized_body["frame"]["correct_mask"])

    def test_csv_label_detection_and_selection(self):
        def upload(content, label_column=None):
            data = {"file": (io.BytesIO(content.encode()), "labels.csv")}
            if label_column is not None:
                data["label_column"] = label_column
            return self.client.post("/api/dataset/upload", data=data, content_type="multipart/form-data")

        content = "a,b,species\n" + "\n".join(
            f"{i},{i % 4},{'setosa' if i < 6 else 'versicolor'}" for i in range(12)
        )
        detected = upload(content)
        self.assertEqual(detected.status_code, 200)
        uploaded = detected.get_json()
        self.assertEqual(uploaded["columns"], ["a", "b"])
        self.assertEqual(uploaded["label_column"], "species")
        self.assertEqual(uploaded["label_names"], ["setosa", "versicolor"])
        self.assertEqual(uploaded["true_labels"], [0] * 6 + [1] * 6)
        self.assertIn("species", uploaded["label_columns"])

        initialized = self.client.post("/api/em/init", json={
            "dataset_id": uploaded["id"], "features": ["a", "b"], "preprocess": "none", "config": {"k": 2},
        })
        self.assertEqual(initialized.status_code, 200)
        body = initialized.get_json()
        self.assertIsNotNone(body["frame"]["correct_mask"])
        self.assertIsNotNone(body["metrics"]["accuracy"])

        without_label = upload(content, "")
        self.assertEqual(without_label.status_code, 200)
        self.assertIsNone(without_label.get_json()["true_labels"])
        self.assertIsNone(without_label.get_json()["label_column"])

        numeric_label = "a,b,class\n" + "\n".join(f"{i},{i % 4},{i % 3}" for i in range(12))
        numeric = upload(numeric_label)
        self.assertEqual(numeric.status_code, 200)
        numeric_body = numeric.get_json()
        self.assertEqual(numeric_body["columns"], ["a", "b"])
        self.assertEqual(numeric_body["label_column"], "class")
        self.assertEqual(numeric_body["label_names"], ["0", "1", "2"])

        invalid = upload(content, "missing")
        self.assertEqual(invalid.status_code, 400)
        unique = "a,b,identifier\n" + "\n".join(f"{i},{i % 4},row-{i}" for i in range(12))
        self.assertEqual(upload(unique, "identifier").status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
