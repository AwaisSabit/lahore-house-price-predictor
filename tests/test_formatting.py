"""Tests for Pakistani rupee formatting."""

from gharprice.formatting import (
    CRORE,
    LAKH,
    format_lakh_crore,
    format_pkr,
    format_price_per_marla,
    pakistani_grouping,
)


def test_grouping_small_numbers():
    assert pakistani_grouping(0) == "0"
    assert pakistani_grouping(999) == "999"
    assert pakistani_grouping(1000) == "1,000"
    assert pakistani_grouping(5000) == "5,000"


def test_grouping_lakh_and_crore():
    assert pakistani_grouping(100_000) == "1,00,000"
    assert pakistani_grouping(1_000_000) == "10,00,000"
    assert pakistani_grouping(10_000_000) == "1,00,00,000"
    assert pakistani_grouping(32_500_000) == "3,25,00,000"
    assert pakistani_grouping(325_000_000) == "32,50,00,000"


def test_lakh_crore_crore_values():
    assert format_lakh_crore(10_000_000) == "Rs 1 crore"
    assert format_lakh_crore(32_500_000) == "Rs 3.25 crore"
    assert format_lakh_crore(71_700_000) == "Rs 7.17 crore"
    assert format_lakh_crore(100_000_000) == "Rs 10 crore"


def test_lakh_crore_lakh_values():
    assert format_lakh_crore(100_000) == "Rs 1 lakh"
    assert format_lakh_crore(8_660_000) == "Rs 86.6 lakh"
    assert format_lakh_crore(9_370_000) == "Rs 93.7 lakh"
    assert format_lakh_crore(500_000) == "Rs 5 lakh"


def test_lakh_crore_below_a_lakh():
    assert format_lakh_crore(45_000) == "Rs 45,000"
    assert format_lakh_crore(5_000) == "Rs 5,000"


def test_lakh_crore_boundaries():
    assert format_lakh_crore(LAKH - 1) == "Rs 99,999"
    assert format_lakh_crore(LAKH) == "Rs 1 lakh"
    assert format_lakh_crore(CRORE - 1) == "Rs 100 lakh"
    assert format_lakh_crore(CRORE) == "Rs 1 crore"


def test_format_pkr_includes_raw_figure():
    assert format_pkr(32_500_000) == "Rs 3.25 crore (Rs 3,25,00,000)"
    assert format_pkr(8_660_000) == "Rs 86.6 lakh (Rs 86,60,000)"


def test_format_pkr_small_value_has_no_double_figure():
    assert format_pkr(45_000) == "Rs 45,000"


def test_format_price_per_marla():
    assert format_price_per_marla(3_250_000) == "Rs 32.5 lakh per marla"
    assert format_price_per_marla(3_750_000) == "Rs 37.5 lakh per marla"


def test_trailing_zeros_are_trimmed():
    assert format_lakh_crore(40_000_000) == "Rs 4 crore"
    assert format_lakh_crore(42_000_000) == "Rs 4.2 crore"
    assert format_lakh_crore(4_250_000) == "Rs 42.5 lakh"
