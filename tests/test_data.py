"""Unit tests for modular arithmetic dataset generation and splitting."""

import pytest

from src.data import make_dataset


def test_mod_add_labels_and_sample_count() -> None:
    ds = make_dataset(p=97, op="add", train_frac=0.3, seed=0)
    assert ds.all_x.shape == (9409, 4)
    assert ds.all_y.shape == (9409,)
    assert ds.vocab_size == 99

    for i in range(ds.all_x.shape[0]):
        a, op_tok, b, eq_tok = ds.all_x[i].tolist()
        c = int(ds.all_y[i].item())
        assert op_tok == 97
        assert eq_tok == 98
        assert c == (a + b) % 97


@pytest.mark.parametrize("frac", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
def test_train_test_no_overlap_and_counts(frac: float) -> None:
    ds = make_dataset(p=97, op="add", train_frac=frac, seed=1)
    expected_train = int(round(9409 * frac))
    expected_test = 9409 - expected_train

    assert ds.train_x.shape[0] == expected_train
    assert ds.test_x.shape[0] == expected_test
    assert ds.train_x.shape[0] + ds.test_x.shape[0] == 9409

    train_idx = set(ds.train_indices.tolist())
    test_idx = set(ds.test_indices.tolist())
    assert len(train_idx) == expected_train
    assert len(test_idx) == expected_test
    assert train_idx.isdisjoint(test_idx)
    assert train_idx | test_idx == set(range(9409))

    train_pairs = {(int(r[0]), int(r[2])) for r in ds.train_x}
    test_pairs = {(int(r[0]), int(r[2])) for r in ds.test_x}
    assert train_pairs.isdisjoint(test_pairs)
    assert len(train_pairs) + len(test_pairs) == 9409


def test_seed_reproducibility() -> None:
    ds_a = make_dataset(p=97, op="add", train_frac=0.3, seed=0)
    ds_b = make_dataset(p=97, op="add", train_frac=0.3, seed=0)
    ds_c = make_dataset(p=97, op="add", train_frac=0.3, seed=1)

    assert (ds_a.train_indices == ds_b.train_indices).all()
    assert (ds_a.test_indices == ds_b.test_indices).all()
    assert not (ds_a.train_indices == ds_c.train_indices).all()


def test_extended_ops() -> None:
    ds_sub = make_dataset(p=97, op="sub", train_frac=0.3, seed=0)
    assert ds_sub.all_x.shape[0] == 9409
    assert int(ds_sub.all_y[0]) == 0
    # a=0, b=1 -> (0 - 1) mod 97 = 96
    assert int(ds_sub.all_y[1]) == 96

    ds_div = make_dataset(p=97, op="div", train_frac=0.3, seed=0)
    assert ds_div.all_x.shape[0] == 97 * 96
    for i in range(ds_div.all_x.shape[0]):
        a, _, b, _ = ds_div.all_x[i].tolist()
        c = int(ds_div.all_y[i].item())
        assert b != 0
        assert (c * b) % 97 == a

    ds_poly = make_dataset(p=97, op="poly", train_frac=0.3, seed=0)
    assert ds_poly.all_x.shape[0] == 9409
    for i in range(200):
        a, _, b, _ = ds_poly.all_x[i].tolist()
        c = int(ds_poly.all_y[i].item())
        assert c == (a * a + a * b + b * b) % 97
