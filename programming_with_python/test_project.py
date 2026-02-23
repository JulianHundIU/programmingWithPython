import unittest
import tempfile
import os
import pandas as pd
import numpy as np
from used_classes import DatasetFromCSV, LeastSquareMatcher
import functs

class DummyDataset:
    """
    Minimal stand-in for DatasetFromCSV used in unit tests.
    It provides .dataSet and .columns, which functs.* expect.
    """
    def __init__(self, df: pd.DataFrame):
        self.dataSet = df
        self.columns = df.columns

class TestDatasetFromCSV(unittest.TestCase):
    def test_dataset_from_csv_reads_file(self):
        """DatasetFromCSV should correctly read a CSV file into a DataFrame."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "train.csv")
            df = pd.DataFrame({"x": [0, 1, 2], "y1": [10, 20, 30]})
            df.to_csv(file_path, index=False)

            ds = DatasetFromCSV(tmpdir, "train.csv")

            # check attributes
            self.assertTrue(hasattr(ds, "dataSet"))
            self.assertTrue(hasattr(ds, "columns"))
            pd.testing.assert_frame_equal(ds.dataSet, df)
            self.assertListEqual(list(ds.columns), ["x", "y1"])

    def test_to_database_returns_row_count(self):
        """to_database should return the number of written rows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "train.csv")
            df = pd.DataFrame({"x": [0, 1, 2], "y1": [10, 20, 30]})
            df.to_csv(file_path, index=False)

            ds = DatasetFromCSV(tmpdir, "train.csv")
            rows_written = ds.to_database("test_training_db")

            self.assertEqual(rows_written, len(df))

class TestLeastSquareMatcher(unittest.TestCase):
    def setUp(self):
        self.matcher = LeastSquareMatcher("test_matcher")

    def test_calc_deviation(self):
        """calc_deviation should return the sum of squared differences."""
        y_base = pd.Series([1.0, 2.0, 3.0])
        y_check = pd.Series([1.0, 3.0, 5.0])

        # differences: [0, 1, 2] -> squares: [0, 1, 4] -> sum: 5
        deviation = self.matcher.calc_deviation(y_base, y_check)

        self.assertEqual(deviation, 5.0)

    def test_calc_largest_single_deviation(self):
        """calc_largest_single_deviation should return the maximum squared difference."""
        y_base = pd.Series([1.0, 2.0, 3.0])
        y_check = pd.Series([1.0, 3.0, 5.0])

        # differences: [0, 1, 2] -> squares: [0, 1, 4] -> max: 4
        max_dev = self.matcher.calc_largest_single_deviation(y_base, y_check)

        self.assertEqual(max_dev, 4.0)

class TestFindIdealFunctions(unittest.TestCase):
    def test_find_ideal_functions_basic_mapping(self):
        """
        findIdealFunctions should pick the column with smallest deviation
        between training and ideal datasets.
        """
        # training: one y-column
        train_df = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            "y1": [0.0, 1.0, 2.0],
        })

        # ideal: two candidates, yA matches y1 exactly, yB is shifted
        ideal_df = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            "yA": [0.0, 1.0, 2.0],   # perfect match
            "yB": [1.0, 2.0, 3.0],   # worse
        })

        base = DummyDataset(train_df)
        comp = DummyDataset(ideal_df)

        saved_heads, four_ideal_functions, max_dev = functs.findIdealFunctions(base, comp)

        # We expect yA to be chosen
        self.assertIn("yA", saved_heads)
        self.assertNotIn("yB", saved_heads)
        # four_ideal_functions should contain x and yA
        self.assertListEqual(sorted(four_ideal_functions.columns.tolist()), ["x", "yA"])
        # max_dev should contain an entry for yA
        self.assertEqual(len(max_dev), 1)
        self.assertEqual(max_dev[0][0], "yA")
        self.assertIsInstance(max_dev[0][1], (int, float))

class TestGenerateFinalOutput(unittest.TestCase):
    def test_generate_final_output_structure_and_assignment(self):
        """
        generateFinalOutput should create the expected columns and assign
        the ideal function with smallest deviation within the threshold.
        """
        # build a minimal ideal-function DataFrame with two functions
        four_ideal_functions = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            "yA": [0.0, 1.0, 2.0],
            "yB": [0.0, 2.0, 4.0],
        })

        # test data: one point exactly on yA, one closer to yB
        test_df = pd.DataFrame({
            "x": [1.0, 2.0],
            "y": [1.0, 4.0],   # x=1 -> y=1 matches yA; x=2 -> y=4 matches yB
        })

        test_data = DummyDataset(test_df)
        saved_heads = ["yA", "yB"]

        # suppose we have precomputed max deviations (small values for test)
        # the real code expects max_dev_df with one row and columns "yA", "yB"
        max_dev_df = pd.DataFrame([{"yA": 0.05, "yB": 0.05}])

        out = functs.generateFinalOutput(
            four_ideal_functions,
            test_data,
            saved_heads,
            max_dev_df
        )

        # Check that essential columns exist
        self.assertIn("X (test func)", out.columns)
        self.assertIn("Y (test func)", out.columns)
        self.assertIn("Delta Y (test func)", out.columns)
        self.assertIn("No. of ideal func", out.columns)

        # For x=1.0, y=1.0 we expect mapping to yA (if within threshold)
        row_x1 = out[out["X (test func)"] == 1.0].iloc[0]
        # For x=2.0, y=4.0 we expect mapping to yB (if within threshold)
        row_x2 = out[out["X (test func)"] == 2.0].iloc[0]

        self.assertEqual(row_x1["No. of ideal func"], "yA")
        self.assertEqual(row_x2["No. of ideal func"], "yB")

if __name__ == "__main__":
    unittest.main()