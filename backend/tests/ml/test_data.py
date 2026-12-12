import numpy as np
import pytest
from yieldguard_ml.data import (
    DataValidationError,
    export_csv,
    feature_names,
    load_secom,
)

from tests.conftest import REAL_DATA


def write(tmp_path, data_rows, label_lines):
    (tmp_path / "secom.data").write_text("\n".join(" ".join(r) for r in data_rows) + "\n")
    (tmp_path / "secom_labels.data").write_text("\n".join(label_lines) + "\n")
    return tmp_path


GOOD_LABELS = ['-1 "19/07/2008 11:55:00"', '1 "19/07/2008 12:32:00"', '-1 "19/07/2008 13:17:00"']


def test_loads_valid_files_and_names_features(tmp_path):
    d = load_secom(write(tmp_path, [["1", "2", "NaN"], ["4", "5", "6"], ["7", "8", "9"]], GOOD_LABELS), strict=False)
    assert d.X.shape == (3, 3) and list(d.X.columns) == feature_names(3)
    assert d.y.tolist() == [0, 1, 0] and np.isnan(d.X.iloc[0, 2])


@pytest.mark.parametrize("labels,msg", [
    (['2 "19/07/2008 11:55:00"'] * 3, "Unexpected label"),
    (GOOD_LABELS[:2], "labels"),
    (['-1 "not a date"'] * 3, "timestamps"),
    (["-1"] * 3, "line 1"),
])
def test_rejects_bad_label_files(tmp_path, labels, msg):
    with pytest.raises(DataValidationError, match=msg):
        load_secom(write(tmp_path, [["1", "2"]] * 3, labels), strict=False)


def test_rejects_ragged_matrix_infinite_values_and_blank_rows(tmp_path):
    with pytest.raises(DataValidationError, match="rectangular"):
        load_secom(write(tmp_path, [["1", "2"], ["3"], ["4", "5"]], GOOD_LABELS), strict=False)
    with pytest.raises(DataValidationError, match="infinite"):
        load_secom(write(tmp_path, [["1", "inf"], ["3", "4"], ["4", "5"]], GOOD_LABELS), strict=False)
    with pytest.raises(DataValidationError, match="entirely missing"):
        load_secom(write(tmp_path, [["NaN", "NaN"], ["3", "4"], ["4", "5"]], GOOD_LABELS), strict=False)


def test_strict_mode_enforces_documented_secom_structure(tmp_path):
    with pytest.raises(DataValidationError, match="documented SECOM structure"):
        load_secom(write(tmp_path, [["1", "2"]] * 3, GOOD_LABELS), strict=True)


def test_missing_files_give_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data download"):
        load_secom(tmp_path)


def test_csv_export_matches_web_interface_format(tmp_path):
    d = load_secom(write(tmp_path, [["1", "2"], ["3", "NaN"], ["4", "5"]], GOOD_LABELS), strict=False)
    out = tmp_path / "x.csv"
    export_csv(d, out, np.array([1, 2]))
    lines = out.read_text().splitlines()
    assert lines[0] == "Time,feature_001,feature_002,label" and len(lines) == 3 and lines[1].endswith(",1")


@pytest.mark.real_data
@pytest.mark.skipif(not REAL_DATA.exists(), reason="SECOM files not downloaded")
def test_real_secom_matches_documented_structure():
    d = load_secom()
    assert d.X.shape == (1567, 590) and int(d.y.sum()) == 104 and int(d.X.isna().sum().sum()) == 41951
