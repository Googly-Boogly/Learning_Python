from calc import add, subtract, multiply, divide
import pytest

def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0
    assert subtract(2, 3) == -1
    assert multiply(2, 3) == 6
    assert divide(4, 2) == 2

    with pytest.raises(ZeroDivisionError):
        divide(10, 0)