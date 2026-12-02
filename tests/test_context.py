from caskade import (
    ActiveContext,
    Module,
    OverrideParam,
    Param,
    ValidContext,
    active_cache,
    backend,
    forward,
)


def test_context_in_context(sim):
    # A simulation may be started inside a running one. It starts from the
    # values of the outer simulation, which are put back when it has finished.
    params = sim.get_values()
    with ActiveContext(sim):
        sim.fill_params(params)
        held = [p._active_value for p in sim.dynamic_params]
        for module in (sim, sim.helper):
            with ActiveContext(module):
                assert module.online
                assert [p._active_value for p in sim.dynamic_params] == held
                for p in module.dynamic_params:
                    p._active_value = None
            assert sim.online and sim.helper.online
            for p, h in zip(sim.dynamic_params, held):
                assert p._active_value is h
    assert not sim.active and not sim.helper.active
    assert all(p._active_value is None for p in sim.all_params)


def test_active_context():

    class TestSim(Module):
        def __init__(self):
            super().__init__()
            self.a = Param("a", 1.0)
            self.b = Param("b")
            self.c = Param("c")

        @forward
        def testfunc(self, a, b, c):
            return a + b + c

    testsim = TestSim()
    params1 = backend.make_array([2.0, 3.0])
    params2 = backend.make_array([4.0, 5.0])
    with ActiveContext(testsim):
        assert testsim.active
        assert testsim.a.active
        assert testsim.b.active
        assert testsim.c.active
        testsim.fill_params(params1)
        assert testsim.testfunc().item() == 6.0
    assert testsim.testfunc(params2).item() == 10.0
    assert testsim.a.value.item() == 1.0
    assert testsim.b.value is None


def test_override_param():

    class TestSim(Module):
        def __init__(self):
            super().__init__()
            self.a = Param("a", 3.0)
            self.b = Param("b", lambda p: p["a"].value)
            self.b.link(self.a)
            self.c = Param("c")
            self.a_vals = (backend.make_array(1.0), backend.make_array(2.0))

        @forward
        def testsubfunc(self, a, b, c):
            return a + b + c

        @forward
        def testfunc(self):
            d = self.testsubfunc()
            d = d + self.testsubfunc(a=backend.make_array(4.0))
            with OverrideParam(self.a, self.a_vals[0]):
                d = d + self.b.value
            with OverrideParam(self.a, self.a_vals[1]):
                d = d + self.b.value
            return d

    testsim = TestSim()
    assert testsim.testfunc(backend.make_array([5.0])).item() == 27.0
    assert testsim.a.value.item() == 3.0


class Reader(Module):
    def __init__(self, x):
        super().__init__()
        self.x = x
        self.y = Param("y", 5.0, shape=())

    @forward
    def total(self, x, y):
        return x + y


class Root(Module):
    def __init__(self, x, reader):
        super().__init__()
        self.x = x
        self.reader = lambda: reader  # not a child, it is a simulator of its own

    @forward
    def run(self, x):
        reader = self.reader()
        inner = reader.total()  # with the value of this simulation
        own = reader.total(backend.as_array([10.0]))  # with one of its own
        return inner, own, x, self.x.value


def test_simulation_from_a_module_that_shares_a_param():
    # Two simulators that share a param, neither is below the other. One is
    # run while the other is running, and must leave its values alone.
    x = Param("x", None, shape=())
    reader = Reader(x)
    root = Root(x, reader)
    inner, own, before, after = root.run(backend.as_array([2.0]))
    assert (float(inner), float(own), float(before), float(after)) == (7.0, 15.0, 2.0, 2.0)
    assert x._active_value is None and not x.active and not reader.active

    with ActiveContext(root):
        root.fill_params(backend.as_array([2.0]))
        assert not reader.active
        with ActiveContext(reader):
            reader.fill_params(backend.as_array([3.0]))
            assert float(x.value) == 3.0
        assert float(x.value) == 2.0
    assert x._active_value is None


class Shared(Module):
    def __init__(self):
        super().__init__()
        self.z = Param("z", None, shape=())

    @active_cache
    @forward
    def heavy(self, z):
        return z * 1.0


class Holder(Module):
    def __init__(self, shared, other=None):
        super().__init__()
        self.shared = shared
        self.other = lambda: other

    @forward
    def run(self):
        first = self.shared.heavy()
        other = self.other()
        inner = None if other is None else other.run(backend.as_array([50.0]))
        return first, inner, self.shared.heavy(), self.shared.z.value


def test_simulation_from_a_module_that_shares_a_module():
    # As above for a shared module, whose ``@active_cache`` results belong to
    # the simulation they were made in
    shared = Shared()
    inner = Holder(shared)
    outer = Holder(shared, inner)
    first, (i_first, _, i_again, i_value), again, value = outer.run(backend.as_array([3.0]))
    assert (float(first), float(again), float(value)) == (3.0, 3.0, 3.0)
    assert (float(i_first), float(i_again), float(i_value)) == (50.0, 50.0, 50.0)
    assert not shared._active_cache and shared.z._active_value is None


def test_valid_context_with_no_params():
    # The empty array that ``get_values`` gives for no params is taken back
    class Sim(Module):
        def __init__(self):
            super().__init__()
            self.v = Param("v", 1.0, shape=())

        @forward
        def f(self, v):
            return v

    sim = Sim()
    with ValidContext(sim):
        values = sim.get_values()
        assert tuple(values.shape) == (0,)
        assert float(sim.f(params=values)) == 1.0
        assert float(sim.f(values)) == 1.0
        sim.set_values(values)
        assert sim.to_valid(values) is values and sim.from_valid(values) is values
    assert float(sim.v.value) == 1.0
