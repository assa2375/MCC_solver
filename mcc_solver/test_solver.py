"""Тесты для mkt_solver.

Запуск: pytest -v
"""
import numpy as np
import pytest

from mkt_solver import (
    start_data,
    generate_matrix_for_coeff,
    generate_vector_free_members,
    solver_matrix,
)


# ---------- фикстуры ----------

@pytest.fixture
def fake_input(monkeypatch):
    """Подменяет builtins.input заданной последовательностью ответов."""
    def _fake(responses):
        it = iter(responses)
        monkeypatch.setattr('builtins.input', lambda _prompt='': next(it))
    return _fake


# ---------- start_data ----------

def test_start_data_returns_positive_int(fake_input):
    fake_input(['3'])
    assert start_data() == 3


def test_start_data_retries_on_invalid(fake_input):
    fake_input(['abc', '3'])
    assert start_data() == 3


def test_start_data_rejects_zero_and_negative(fake_input):
    fake_input(['0', '-1', '2'])
    assert start_data() == 2


# ---------- generate_matrix_for_coeff ----------

def test_matrix_2x2(fake_input, capsys):
    fake_input(['10', '-5', '-5', '15'])
    m = generate_matrix_for_coeff(2)
    capsys.readouterr()  # сброс памятки
    assert m == [[10.0, -5.0], [-5.0, 15.0]]


def test_matrix_1x1(fake_input, capsys):
    fake_input(['7'])
    m = generate_matrix_for_coeff(1)
    capsys.readouterr()
    assert m == [[7.0]]


def test_matrix_3x3_shape(fake_input, capsys):
    fake_input(['1', '0', '0',
                '0', '2', '0',
                '0', '0', '3'])
    m = generate_matrix_for_coeff(3)
    capsys.readouterr()
    assert len(m) == 3
    assert all(len(row) == 3 for row in m)
    assert m[1][1] == 2.0


def test_matrix_retries_on_invalid(fake_input, capsys):
    # первый ответ мусорный — должен повторить ввод
    fake_input(['abc', '10'])
    m = generate_matrix_for_coeff(1)
    capsys.readouterr()
    assert m == [[10.0]]


# ---------- generate_vector_free_members ----------

def test_emf_vector(fake_input):
    fake_input(['12', '0'])
    assert generate_vector_free_members(2) == [12.0, 0.0]


def test_emf_retries_on_invalid(fake_input):
    fake_input(['abc', '5'])
    assert generate_vector_free_members(1) == [5.0]


# ---------- solver_matrix ----------

def test_solver_1x1(capsys):
    solver_matrix([[2]], [4], 1)
    out = capsys.readouterr().out
    assert '2.000' in out


def test_solver_2x2_known_solution(capsys):
    # R = [[10, -5], [-5, 15]], E = [12, 0]  =>  I = [1.44, 0.48]
    solver_matrix([[10, -5], [-5, 15]], [12, 0], 2)
    out = capsys.readouterr().out
    assert '1.440' in out
    assert '0.480' in out


def test_solver_diagonal_3x3(capsys):
    # диагональная матрица => решение совпадает с E / diag
    solver_matrix(
        [[2, 0, 0], [0, 3, 0], [0, 0, 4]],
        [4, 9, 16],
        3,
    )
    out = capsys.readouterr().out
    assert '2.000' in out
    assert '3.000' in out
    assert '4.000' in out


def test_solver_degenerate_matrix(capsys):
    # ранг = 1 < 2 => ветка matrix_rank
    solver_matrix([[1, -1], [-1, 1]], [1, 1], 2)
    out = capsys.readouterr().out
    assert 'невозможен' in out.lower() or 'вырождена' in out.lower()


def test_solver_linalg_error_branch(monkeypatch, capsys):
    """Если matrix_rank обманут, а solve бросает LinAlgError — не должно падать."""
    monkeypatch.setattr(np.linalg, 'matrix_rank', lambda _x: 2)

    def _raise(_a, _b):
        raise np.linalg.LinAlgError('Singular matrix')

    monkeypatch.setattr(np.linalg, 'solve', _raise)

    # Не должно бросить NameError; должно напечатать сообщение
    solver_matrix([[1, 2], [3, 4]], [1, 2], 2)
    out = capsys.readouterr().out
    assert 'вырождена' in out.lower()
