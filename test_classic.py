"""Regression tests for the ten non-EM local algorithm pages."""
import unittest

import numpy as np

from classic_algorithms import run_association, run_numeric
from server import app, generate_dataset


TRANSACTIONS = [
    ["牛奶", "面包", "黄油"],
    ["牛奶", "面包"],
    ["牛奶", "黄油"],
    ["面包", "黄油"],
    ["牛奶", "面包", "啤酒"],
    ["牛奶", "面包"],
]


def blobs(seed=7, n=60):
    rng = np.random.default_rng(seed)
    X = np.vstack([
        rng.normal([-2.5, -0.5], 0.45, (n, 2)),
        rng.normal([2.5, 0.5], 0.45, (n, 2)),
    ])
    y = np.repeat([0, 1], n)
    return X, y


class AssociationTests(unittest.TestCase):
    def test_apriori_and_fp_growth_agree(self):
        config = {"min_support": 0.34, "min_confidence": 0.5, "min_lift": 0, "max_len": 3}
        apriori = run_association("apriori", TRANSACTIONS, config)
        fp_tree = run_association("fp-tree", TRANSACTIONS, config)
        first = {tuple(row["items"]): row["count"] for row in apriori["itemsets"]}
        second = {tuple(row["items"]): row["count"] for row in fp_tree["itemsets"]}
        self.assertEqual(first, second)
        self.assertEqual(first[("牛奶",)], 5)
        self.assertEqual(first[("牛奶", "面包")], 4)
        self.assertGreater(apriori["metrics"]["rule_count"], 0)
        self.assertEqual(apriori["rules"], fp_tree["rules"])
        self.assertEqual(fp_tree["tree"]["name"], "∅")

    def test_association_input_validation(self):
        response = app.test_client().post("/api/classic/run", json={
            "algorithm": "apriori", "transactions": [["牛奶"]], "config": {},
        })
        self.assertEqual(response.status_code, 400)


class SupervisedTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = blobs()

    def test_tree_variants_and_cart(self):
        for algorithm, config in [("tree", {"variant": "id3"}), ("tree", {"variant": "c45"}), ("cart", {})]:
            with self.subTest(algorithm=algorithm, config=config):
                result = run_numeric(algorithm, self.X, self.y, {**config, "max_depth": 4, "seed": 7})
                self.assertGreaterEqual(result["metrics"]["accuracy"], 0.9)
                self.assertEqual(len(result["test_mask"]), len(self.X))
                self.assertIsNotNone(result["boundary"])
                self.assertGreaterEqual(result["metrics"]["leaves"], 2)

    def test_knn_query_and_neighbors(self):
        result = run_numeric("knn", self.X, self.y, {
            "k": 5, "query": [-2.5, -0.5], "preprocess": "zscore", "seed": 7,
        })
        self.assertEqual(result["query"]["prediction"], 0)
        self.assertEqual(len(result["neighbors"]), 5)
        self.assertGreaterEqual(result["metrics"]["accuracy"], 0.95)
        distances = [row["distance"] for row in result["neighbors"]]
        self.assertEqual(distances, sorted(distances))

    def test_bp_learns_and_records_history(self):
        result = run_numeric("bp", self.X, self.y, {
            "epochs": 180, "learning_rate": 0.15, "hidden": 6, "preprocess": "zscore", "seed": 7,
        })
        self.assertGreaterEqual(result["metrics"]["accuracy"], 0.9)
        self.assertGreater(len(result["history"]), 10)
        self.assertLess(result["history"][-1]["loss"], result["history"][0]["loss"])
        self.assertEqual(result["network"]["parameters"], 25)

    def test_adaboost_stumps_and_weights(self):
        result = run_numeric("adaboost", self.X, self.y, {
            "n_estimators": 20, "learning_rate": 0.6, "preprocess": "zscore", "seed": 7,
        })
        self.assertGreaterEqual(result["metrics"]["accuracy"], 0.9)
        self.assertGreater(len(result["estimators"]), 1)
        self.assertAlmostEqual(result["history"][-1]["accuracy"], result["metrics"]["train_accuracy"], places=8)
        train_weights = np.asarray(result["sample_weights"])[~np.asarray(result["test_mask"])]
        self.assertAlmostEqual(float(train_weights.sum()), 1.0, places=8)


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = blobs(n=45)

    def test_pam_and_clarans(self):
        for variant in ("pam", "clarans"):
            with self.subTest(variant=variant):
                result = run_numeric("k-medoids", self.X, self.y, {
                    "variant": variant, "k": 2, "preprocess": "zscore", "seed": 7,
                    "max_neighbor": 30, "num_local": 2,
                })
                self.assertEqual(result["metrics"]["clusters"], 2)
                self.assertEqual(len(result["medoids"]), 2)
                self.assertGreater(result["metrics"]["silhouette"], 0.5)
                self.assertGreater(result["metrics"]["runtime_ms"], 0)

    def test_agnes_and_diana(self):
        for variant in ("agnes", "diana"):
            with self.subTest(variant=variant):
                result = run_numeric("hierarchical", self.X, self.y, {
                    "variant": variant, "k": 2, "preprocess": "zscore", "linkage": "average",
                })
                self.assertEqual(result["metrics"]["clusters"], 2)
                self.assertEqual(len(result["merges"]), len(self.X) - 2 if variant == "agnes" else 1)
                self.assertEqual(len(result["labels"]), len(self.X))

    def test_dbscan_finds_dense_groups(self):
        result = run_numeric("dbscan", self.X, self.y, {
            "eps": 0.35, "min_samples": 4, "preprocess": "zscore",
        })
        self.assertGreaterEqual(result["metrics"]["clusters"], 2)
        self.assertEqual(result["metrics"]["noise_count"], result["labels"].count(-1))
        self.assertEqual(len(result["core_mask"]), len(self.X))


class ClassicAPITests(unittest.TestCase):
    def test_tree_api_and_binary_guard(self):
        client = app.test_client()
        dataset = generate_dataset({"preset": "three_blobs", "samples": 90, "seed": 4})
        payload = {"dataset_id": dataset["id"], "features": ["X₁", "X₂"], "config": {"max_depth": 3}}
        response = client.post("/api/classic/run", json={**payload, "algorithm": "tree"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["kind"], "classification")
        rejected = client.post("/api/classic/run", json={**payload, "algorithm": "bp"})
        self.assertEqual(rejected.status_code, 400)

    def test_association_api(self):
        response = app.test_client().post("/api/classic/run", json={
            "algorithm": "fp-tree", "transactions": TRANSACTIONS,
            "config": {"min_support": 0.3, "min_confidence": 0.5, "min_lift": 0},
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["metrics"]["transactions"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
