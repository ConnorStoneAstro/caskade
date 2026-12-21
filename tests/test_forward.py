from caskade import (
    Module,
    Param,
    forward,
    ValidContext,
    FillParamsError,
    FillParamsSequenceError,
    FillParamsMappingError,
    FillParamsArrayError,
    backend,
)

import pytest


def test_forward():

    class TestSim(Module):
        def __init__(self, a, b_shape, c, m1):
            super().__init__("test_sim")
            self.a = Param("a", a)
            self.b = Param("b", None, b_shape, dynamic=True)
            self.c = Param("c", c)
            self.m1 = m1

        @forward
        def testfun(self, x, a=None, b=None, c=None):
            y = self.m1(live_c=c + x)
            return x + a + b + y[..., None]

    class TestSubSim(Module):
        def __init__(self, d=None, e=None, f=None):
            super().__init__()
            self.d = Param("d", d, dynamic=True)
            self.e = Param("e", e, dynamic=True)
            self.f = Param("f", f, dynamic=True)

        @forward
        def __call__(self, d=None, e=None, live_c=None):
            return d + e + backend.sum(live_c)

    sub1 = TestSubSim()
    main1 = TestSim(2.0, (2, 2), None, sub1)
    main1.c = main1.b

    # check graph generation
    print(main1)
    graph = main1.graphviz()
    assert graph is not None, "should return a graphviz object"

    # Dont provide params
    with pytest.raises(FillParamsError):
        main1.testfun()

    # List as params
    params = [
        backend.module.ones((2, 2)),
        backend.make_array(3.0),
        backend.make_array(4.0),
        backend.make_array(1.0),
    ]
    result = main1.testfun(1.0, params=params)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, params)
    assert result.shape == (2, 2)
    # valid context
    assert main1.from_valid(main1.to_valid(params)) == params
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (2, 2)
        assert backend.all(valid_result == result).item()
    # Wrong number of params, too few
    with pytest.raises(FillParamsError):
        result = main1.testfun(1.0, params=[])
    with pytest.raises(FillParamsSequenceError):
        result = main1.testfun(1.0, params=params[:3])
    with pytest.raises(FillParamsSequenceError):
        main1.to_valid(params[:3])
    with pytest.raises(FillParamsSequenceError):
        main1.from_valid(params[:3])
    # Wrong number of params, too many
    badparams = params + params + params
    with pytest.raises(FillParamsSequenceError):
        result = main1.testfun(1.0, params=badparams)
    with pytest.raises(FillParamsSequenceError):
        main1.to_valid(badparams)
    with pytest.raises(FillParamsSequenceError):
        main1.from_valid(badparams)

    # Tensor as params
    params = backend.concatenate(tuple(p.flatten() for p in params))
    result = main1.testfun(1.0, params=params)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, params)
    assert result.shape == (2, 2)
    # valid context
    assert backend.all(main1.from_valid(main1.to_valid(params)) == params).item()
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (2, 2)
        assert backend.all(valid_result == result).item()
    # Wrong number of params, too few
    with pytest.raises(FillParamsError):
        result = main1.testfun(1.0, backend.as_array([]))
    with pytest.raises(FillParamsArrayError):
        result = main1.testfun(1.0, params[:-3])
    # Wrong number of params, too many
    with pytest.raises(FillParamsArrayError):
        result = main1.testfun(1.0, backend.concatenate((params, params)))

    # Batched tensor as params
    params = backend.module.stack([params] * 3, axis=0)[:, None]  # shape (3, 1, nparams)
    result = main1.testfun(backend.make_array((1.0, 1.0)), params=params)
    assert result.shape == (3, 3, 2, 2)
    result = main1.testfun(backend.make_array((1.0, 1.0)), params)
    assert result.shape == (3, 3, 2, 2)
    # valid context
    assert backend.all(main1.from_valid(main1.to_valid(params)) == params).item()
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (3, 3, 2, 2)
        assert backend.all(valid_result == result).item()

    # Dict as params, sub element is tensor
    params = {"b": backend.module.ones((2, 2)), "m1": backend.make_array((3.0, 4.0, 1.0))}
    result = main1.testfun(1.0, params=params)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, params)
    assert result.shape == (2, 2)
    # valid context
    reparam = main1.from_valid(main1.to_valid(params))
    for key in params:
        assert backend.all(reparam[key] == params[key]).item()
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (2, 2)
        assert backend.all(valid_result == result).item()
    # Wrong name for params
    params = {"q": backend.module.ones((2, 2)), "m1": backend.make_array((3.0, 4.0, 1.0))}
    with pytest.raises(FillParamsMappingError):
        result = main1.testfun(1.0, params=params)
    with pytest.raises(FillParamsMappingError):
        main1.to_valid(params)
    with pytest.raises(FillParamsMappingError):
        main1.from_valid(params)

    # Dict as params, sub element is list
    params = {
        "b": backend.module.ones((2, 2)),
        "m1": [backend.make_array(3.0), backend.make_array(4.0), backend.make_array(1.0)],
    }
    result = main1.testfun(1.0, params=params)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, params)
    assert result.shape == (2, 2)
    # valid context
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (2, 2)
        assert backend.all(valid_result == result).item()

    # Dict as params, sub element is dict
    params = {
        "b": backend.module.ones((2, 2)),
        "m1": {
            "d": backend.make_array(3.0),
            "e": backend.make_array(4.0),
            # "f": backend.make_array(1.0), # missing but not needed
        },
    }
    result = main1.testfun(1.0, params=params)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, params)
    assert result.shape == (2, 2)
    # valid context
    with ValidContext(main1):
        valid_result = main1.testfun(1.0, params=main1.to_valid(params))
        assert valid_result.shape == (2, 2)
        assert backend.all(valid_result == result).item()
    # Missing param
    params = {
        # "b": backend.module.ones((2, 2)),
        "m1": {
            "d": backend.make_array(3.0),
            "e": backend.make_array(4.0),
            "f": backend.make_array(1.0),
        },
    }
    with pytest.raises(FillParamsError):
        result = main1.testfun(1.0, params=params)

    # All params static
    main1.b = backend.module.ones((2, 2))
    sub1.d = backend.make_array(3.0)
    sub1.e = backend.make_array(4.0)
    sub1.f = backend.make_array(1.0)
    main1.to_static(False)
    result = main1.testfun(1.0)
    assert result.shape == (2, 2)
    result = main1.testfun(1.0, [])
    assert result.shape == (2, 2)

    # dynamic with no shape
    main1.b = None
    main1.b.to_dynamic(None)
    main1.b.shape = None
    with pytest.raises(FillParamsArrayError):
        main1.testfun(1.0, params=backend.module.ones(4))
    result = main1.testfun(1.0, params=[backend.module.ones((2, 2))])
    assert result.shape == (2, 2)

    # wrong parameter type
    with pytest.raises(TypeError):
        main1.testfun(1.0, params=None)
    with pytest.raises(TypeError):
        main1.to_valid(None)
    with pytest.raises(TypeError):
        main1.from_valid(None)


def test_fill_params_array_error_without_shapes():
    # The shapes that the array is cut into default to those of the params
    a = Param("a", [1.0, 2.0], shape=(2,))
    b = Param("b", 3.0, shape=())
    error = FillParamsArrayError("sim", backend.make_array([1.0, 2.0]), (a, b))
    assert "3" in str(error) and "sim" in str(error)


@pytest.mark.parametrize("valid", [False, True], ids=["plain", "valid"])
def test_params_given_as_a_single_number(valid):
    # Params are a vector, a single value is a vector of length one, never a scalar
    class Sim(Module):
        def __init__(self):
            super().__init__("sim")
            self.a = Param("a", 2.0, valid=(0, None), dynamic=True)
            self.b = Param("b", 3.0)

        @forward
        def f(self, a, b):
            return a + b

    sim = Sim()
    vector = backend.make_array([5.0])  # the vector of a single value
    scalar = backend.make_array(5.0)

    def call(params=None):
        # Inside a ValidContext the params are in the unconstrained space,
        # so the values to give are asked for there as well
        if valid:
            with ValidContext(sim):
                return sim.f(sim.get_values() if params is None else params)
        return sim.f(sim.get_values() if params is None else params)

    assert backend.to_numpy(call()).item() == 5.0  # 2 + 3
    with pytest.raises(FillParamsError, match="single number"):
        call(scalar)
    with pytest.raises(FillParamsError, match="single number"):
        call(5.0)
    with pytest.raises(FillParamsError, match="single number"):
        call(backend.make_array([[5.0]])[0, 0])  # an entry of a batch, not a vector
    with pytest.raises(FillParamsError, match=r"shape \(1,\)"):
        sim.set_values(scalar)
    with pytest.raises(FillParamsError, match="single number"):
        sim.set_values(5.0, dynamic=False)
    with pytest.raises(FillParamsError, match="single number"):
        sim.to_valid(scalar)

    # The vector of one entry is a single simulation, not a batch
    sim.set_values(vector)
    assert sim.a.value.shape == ()
    assert backend.to_numpy(sim.f()).shape == ()
    assert backend.to_numpy(call(vector)).shape == ()
