import os
import numpy as np

from caskade import (
    Module,
    Param,
    NodeList,
    NodeTuple,
    ActiveStateError,
    ActiveContext,
    NodeConfigurationError,
    ParamConfigurationError,
    backend,
    forward,
    ValidContext,
)

import pytest


def test_module_creation():
    m1 = Module("test1")
    m2 = Module("test2")
    m1.mod = m2
    assert m1["mod"] == m2
    p1 = Param("test1")
    m2.p = p1
    assert m2["p"] == p1
    assert m1.mod.p == p1
    assert m1.dynamic_params == (p1,)
    assert m2.dynamic_params == (p1,)


def test_module_graphviz(sim, needs_dot):
    sim.helper.h1.to_static(None)
    graph = sim.graphviz(saveto="test_graph.pdf")
    assert graph is not None, "should return a graphviz object"
    assert os.path.exists("test_graph.pdf")
    os.remove("test_graph.pdf")


def test_module_graphviz_hierarchical(hierarchical_sim, needs_dot):
    graph = hierarchical_sim.graphviz(saveto="test_graph.pdf")
    assert graph is not None, "should return a graphviz object"
    assert os.path.exists("test_graph.pdf")
    os.remove("test_graph.pdf")


def test_module_print(sim):
    result = str(sim)
    assert all(node.name in result for node in sim.topological_ordering())


def test_module_print_hierarchical(hierarchical_sim):
    result = str(hierarchical_sim)
    assert all(node.name in result for node in hierarchical_sim.topological_ordering())


def test_module_methods(sim):
    with pytest.raises(ActiveStateError):
        sim.fill_params([1.0, 2.0, 3.0])

    with ActiveContext(sim):
        with pytest.raises(ActiveStateError):
            sim.set_values(())


def test_module_delattr():
    class TestModule(Module):
        def __init__(self, name, init_param):
            super().__init__(name)
            self.p = init_param

    initparam = Param("p")
    m = TestModule("test", initparam)
    newparam = Param("p")
    m.p = newparam
    assert m.p is initparam, "Module should not allow overwriting of parameters"
    del m.p
    m.p = newparam
    assert m.p is not initparam, "Module should allow deletion of parameters"
    assert m.p is newparam, "Module should allow setting of parameters"


@pytest.mark.parametrize("params_type", ["array", "list", "dict"])
def test_input_methods(sim, params_type):
    sim.to_dynamic(False)
    p0 = sim.get_values(params_type)
    val = sim.run_sim(10, 11, p0)
    # Check value
    assert backend.module.allclose(val, backend.make_array(781))
    # Check last arg vs kwarg
    assert backend.module.allclose(val, sim.run_sim(10, 11, params=p0))
    # Try no input
    assert backend.module.allclose(sim.sub_sim(), backend.as_array(9))
    # Check last arg vs no arg
    sim.to_static()  # Make sure to hit both conditions for test
    sim.to_static(False)
    assert backend.module.allclose(val, sim.run_sim(10, 11))
    assert backend.module.allclose(val, sim.run_sim(10, 11, ()))


@pytest.mark.parametrize("params_type", ["array", "list", "dict"])
def test_input_methods_hierarchical(hierarchical_sim, params_type):
    sim = hierarchical_sim
    sim.to_dynamic(False)
    p0 = sim.get_values(params_type)
    val = sim.run_sim(10, 11, p0)
    # Check value
    assert np.allclose(backend.to_numpy(val), 781.0)
    # Check last arg vs kwarg
    assert np.allclose(backend.to_numpy(val), backend.to_numpy(sim.run_sim(10, 11, params=p0)))
    # Check doubling
    if params_type == "array":
        assert np.allclose(2 * backend.to_numpy(val), sim.run_sim(20, 22, 2 * p0))


@pytest.mark.parametrize("params_type", ["array"])  # ["array", "list", "dict"])
def test_input_methods_multi_hierarchical(multi_hierarchical_sim, params_type):
    sim = multi_hierarchical_sim
    sim.to_dynamic(False)
    p0 = sim.get_values(params_type)
    assert p0.shape[0] == 6
    val = sim.run_sim(10, 11, p0[0])
    # Check value
    assert np.allclose(backend.to_numpy(val), 3676.0)
    # Check last arg vs kwarg
    assert np.allclose(backend.to_numpy(val), backend.to_numpy(sim.run_sim(10, 11, params=p0[0])))
    # Check doubling
    assert np.allclose(2 * backend.to_numpy(val), sim.run_sim(20, 22, 2 * p0[0]))


def test_finders(sim):
    sim.to_dynamic(False)
    assert sim.find_param(0)[0] is sim.workers[0].w2
    assert sim.find_param(0)[1] == (0, 0)
    assert all(a[0] is b for a, b in zip(sim.find_param([19, -1]), [sim.helper.h1, sim.s1]))
    with pytest.raises(IndexError):
        sim.find_param(100)

    assert sim.find_param(0, scheme="list") is sim.workers[0].w2
    with pytest.raises(NotImplementedError):
        sim.find_param(0, scheme="dict")
    with pytest.raises(ValueError):
        sim.find_param(0, scheme="funky")

    assert sim.find_index(sim.workers[0].w2) == slice(0, 4)
    assert sim.find_index((sim.helper.h1, sim.s1)) == (19, 27)
    assert sim.find_index(sim.helper) == (19, slice(20, 22))
    with pytest.raises(ValueError):
        sim.find_index(Param("bad_param"))

    assert sim.find_index(sim.workers[0].w2, scheme="list") == 0
    with pytest.raises(ValueError):
        sim.find_index(Param("bad_param"), scheme="list")
    with pytest.raises(NotImplementedError):
        sim.find_index(sim.s1, scheme="dict")
    with pytest.raises(ValueError):
        sim.find_index(sim.s1, scheme="funky")

    sim.workers[1].w2.group = 1
    sim.helper.h1.group = 1
    sim.workers[4].w1.group = 1
    assert sim.find_param(0, 1)[0] is sim.workers[1].w2
    assert sim.find_param(0, 1)[1] == (0, 0)
    assert all(a[0] is b for a, b in zip(sim.find_param([16, -1], 0), [sim.helper.h2, sim.s1]))
    with pytest.raises(IndexError):
        sim.find_param(25, 0)

    assert sim.find_index(sim.workers[0].w2) == (0, slice(0, 4))
    assert sim.find_index(sim.workers[1].w2) == (1, slice(0, 4))
    assert sim.find_index((sim.helper.h1, sim.s1)) == ((1, 4), (0, 21))
    with pytest.raises(ValueError):
        sim.find_index(Param("bad_param"))

    assert sim.find_index(sim.workers[0].w2, scheme="list") == (0, 0)
    with pytest.raises(ValueError):
        sim.find_index(Param("bad_param"), scheme="list")
    with pytest.raises(NotImplementedError):
        sim.find_index(sim.s1, scheme="dict")
    with pytest.raises(ValueError):
        sim.find_index(sim.s1, scheme="funky")


def test_finders_hierarchical(hierarchical_sim):
    sim = hierarchical_sim
    sim.to_dynamic(False)
    print(sim.param_order())
    assert sim.find_param(0)[0] is sim.helper.h1
    assert sim.find_param(0)[1] == ()
    assert all(a[0] is b for a, b in zip(sim.find_param([19, -1]), [sim.worker.w2, sim.s1]))
    with pytest.raises(IndexError):
        sim.find_param(100)

    assert sim.find_index(sim.worker.w2) == slice(8, 28)
    assert sim.find_index((sim.helper.h1, sim.s1)) == (0, 28)
    with pytest.raises(ValueError):
        sim.find_index(Param("bad_param"))


def nested_double(params):
    new_params = {}
    for param in params:
        if isinstance(params[param], dict):
            new_params[param] = nested_double(params[param])
        else:
            new_params[param] = 2 * params[param]
    return new_params


# @pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("group", [0, 1])
@pytest.mark.parametrize("params_type", ["array", "list", "dict"])
def test_get_set_values(sim, group, params_type, capsys):

    sim.helper.h1.group = group
    for i in range(5):
        sim.workers[i].w1.group = i * group

    sim.to_dynamic(False)
    sim.s1 = None
    # Try to get auto params when not all dynamic values available
    with pytest.raises(ParamConfigurationError):
        sim.get_values(params_type)
    sim.s1 = 9

    p0 = sim.get_values(params_type)
    res = sim.run_sim(10, 11, p0)
    assert res == 781

    if group == 0:  # fixme, group version test
        if params_type == "array":
            assert p0.shape == (28,)
            assert isinstance(p0, backend.array_type)
            p1 = p0 * 2
        elif params_type == "list":
            assert len(p0) == 12
            assert isinstance(p0, list)
            p1 = list(p * 2 for p in p0)
        else:
            assert isinstance(p0, dict)
            p0str = str(p0)
            assert all(p.name in p0str for p in sim.dynamic_params)
            p1 = nested_double(p0)

        sim.set_values(p1)
        p = sim.get_values()
        assert backend.module.allclose(sim.run_sim(20, 22, p), 2 * res)

    sim.set_values(p0)
    p = sim.get_values()
    assert backend.module.allclose(sim.run_sim(10, 11, p), res)

    sim.to_static(False)
    assert backend.module.allclose(sim.run_sim(10, 11), res)
    assert len(sim.get_values(params_type)) == 0

    sim.helper.to_dynamic()
    p = sim.get_values()
    assert backend.module.allclose(sim.run_sim(10, 11, p), res)

    # Ensure no spurious output
    captured = capsys.readouterr()
    assert captured.out == ""


def test_module_graph_tracking(sim):
    sim.to_dynamic(False)
    assert len(sim.dynamic_params) == 12
    assert len(sim.static_params) == 0
    assert len(sim.pointer_params) == 1


def test_batched_build_params_array(sim):
    sim.to_dynamic(False)
    sim.helper.h2 = np.ones((4, 2))  # batch_shape = (4,)
    vals = sim.get_values()
    assert vals.shape == (4, 28)

    res = sim.run_sim(10, 11, vals[0])

    if backend.backend == "torch":
        assert backend.module.allclose(
            res, backend.module.vmap(sim.run_sim, in_dims=(None, None, 0))(10, 11, vals)
        )

    # Missmatched batch shapes
    sim.workers[4].w1 = np.ones((5, 5))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        sim.get_values("array")

    # Multi-dim batching
    sim.workers[4].w1 = np.ones((5, 4))
    vals = sim.get_values()
    assert vals.shape == (5, 4, 28)


def test_module_and_collection():

    M = Module("M")
    M.p = Param("p")
    S = Module("S")
    S.p = Param("p")
    N = NodeTuple((Param("c"), S), name="N")
    M.lp = NodeTuple((Param("a"), Param("b"), Param("c"), S, N), name="lp")
    D = Module("D")
    S.d = D
    D.p = Param("p")
    D.p2 = Param("p2")

    params = {
        "p": 1.0,
        "lp": {
            "a": 2.0,
            "b": 3.0,
            "c": 4.0,
            "S": {"p": 5.0, "d": {"p": 5.5, "p2": 5.75}},
            "N": {"c": 6.0},
        },
    }

    with ActiveContext(M):
        M.fill_params(params)

    params = {
        "p": 1.0,
        "lp": {"a": 2.0, "b": 3.0, "c": 4.0, "S": [5.0, 5.5, 5.75], "N": {"c": 6.0}},
    }

    with ActiveContext(M):
        M.fill_params(params)

    assert not M.static
    assert N.dynamic
    assert not N.static


def test_meta_link():
    a = Module()
    b = Module()
    a.meta.b = b
    assert len(a.children) == 0
    assert len(b.parents) == 0


@pytest.mark.parametrize("group", [0, 1])
@pytest.mark.parametrize("params_type", ["array", "list", "dict"])
def test_valid(sim, params_type, group, capsys):
    sim.to_dynamic(False)

    sim.helper.h1.group = group
    for i in range(5):
        sim.workers[i].w1.group = i * group

    init_params = sim.get_values()

    round_trip_params = sim.from_valid(sim.to_valid(init_params))

    with ValidContext(sim):
        params = sim.get_values(params_type)
        sim.set_values(params)

    if group == 0:
        assert backend.module.allclose(init_params, round_trip_params)
        assert backend.module.allclose(init_params, sim.get_values())
    else:
        assert len(sim.dynamic_param_groups) > 1
        final_params = sim.get_values()
        for i in range(len(sim.dynamic_param_groups)):
            assert backend.module.allclose(init_params[i], round_trip_params[i])
            assert backend.module.allclose(init_params[i], final_params[i])

    # Ensure no spurious output
    captured = capsys.readouterr()
    assert captured.out == ""


@pytest.mark.parametrize("group", [0, 1])
@pytest.mark.parametrize("params_type", ["array", "list", "dict"])
def test_valid_hierarchical(hierarchical_sim, params_type, group, capsys):
    sim = hierarchical_sim
    sim.to_dynamic(False)

    sim.helper.h1.group = group
    sim.worker.w2.group = 2 * group

    init_params = sim.get_values()

    round_trip_params = sim.from_valid(sim.to_valid(init_params))

    with ValidContext(sim):
        params = sim.get_values(params_type)
        sim.set_values(params)

    if group == 0:
        assert backend.module.allclose(init_params, round_trip_params)
        assert backend.module.allclose(init_params, sim.get_values())
    else:
        assert len(sim.dynamic_param_groups) > 1
        final_params = sim.get_values()
        for i in range(len(sim.dynamic_param_groups)):
            assert backend.module.allclose(init_params[i], round_trip_params[i])
            assert backend.module.allclose(init_params[i], final_params[i])

    # Ensure no spurious output
    captured = capsys.readouterr()
    assert captured.out == ""


def test_module_replace_child():
    main = Module("main")
    sub1 = Module("sub1")
    sub1.p = Param("p", 1.0)
    sub2 = Module("sub2")
    sub2.q = Param("q", None)

    main.sub = sub1
    assert main.static_params == (sub1.p,)

    # Assigning another module replaces the child, as for any attribute
    main.sub = sub2
    assert main.sub is sub2
    assert main.children == {"sub": sub2}
    assert main not in sub1.parents
    assert main.static_params == ()
    assert main.dynamic_params == (sub2.q,)

    # A collection is replaced the same way
    main.subs = [sub1]
    main.subs = [sub1, sub2]
    assert isinstance(main.subs, NodeList)
    assert len(main.subs) == 2
    assert main.children["subs"] is main.subs

    # Assigning a plain value over a module removes it from the graph too
    main.sub = None
    main.subs = None
    assert main.sub is None
    assert main.children == {}
    assert main.dynamic_params == ()

    # Assigning to a Param child still sets the value of the Param
    main.x = Param("x", 1.0)
    main.x = 2.0
    assert isinstance(main.x, Param)
    assert main.x.value.item() == 2.0


def test_module_assign_node_before_init():
    class EarlyParam(Module):
        def __init__(self):
            self.p = Param("p", 1.0)
            super().__init__("early")

    with pytest.raises(NodeConfigurationError, match=r"super\(\).__init__\(\)"):
        EarlyParam()

    class EarlyList(Module):
        def __init__(self):
            self.subs = [Module("a"), Module("b")]
            super().__init__("early")

    with pytest.raises(NodeConfigurationError, match=r"super\(\).__init__\(\)"):
        EarlyList()

    class Fine(Module):
        def __init__(self):
            self.n = 3
            self.options = {"a": 1}
            super().__init__("fine")
            self.p = Param("p", 1.0)

    fine = Fine()
    assert fine.n == 3
    assert fine.options == {"a": 1}
    assert fine.static_params == (fine.p,)


def test_module_setattr_errors_not_hidden():
    class Loud(Module):
        @property
        def broken(self):
            raise AttributeError("something is wrong in here")

    main = Loud("main")
    main.p = Param("p", shape=(2,))
    # An error raised while assigning must reach the user
    with pytest.raises(ParamConfigurationError):
        main.p = [1.0, 2.0, 3.0]
    with pytest.raises(AttributeError):
        main.broken = 1


def test_module_without_children():
    class Empty(Module):
        @forward
        def add_one(self, x):
            return x + 1

    empty = Empty("empty")
    assert empty.all_params == ()
    assert empty.add_one(1) == 2


class Buffered(Module):
    """A module with an array of its own to move, as a user would write it."""

    def __init__(self, name, **children):
        super().__init__(name)
        for key, child in children.items():
            setattr(self, key, child)
        self.p = Param("p", 1.0)
        self.moves = []

    def to(self, device=None, dtype=None):
        if dtype is None:  # a default of its own, passed on to the nodes below
            dtype = backend.module.float32
        super().to(device, dtype)
        self.moves.append(dtype)
        return self


def test_to_moves_each_node_once(monkeypatch):
    # Two modules per layer that each hold both modules of the next layer, the
    # number of paths through the graph doubles with every layer
    layer = [Buffered(f"L6_{j}") for j in range(2)]
    for d in range(5, -1, -1):
        layer = [Buffered(f"L{d}_{j}", **{c.name: c for c in layer}) for j in range(2)]
    top = Module("top")
    top.a, top.b = layer
    top.q = Param("q", 2.0)
    top.r = Param("r", lambda p: p.q.value * 2, link=top.q)  # one more path to q

    nodes = top.topological_ordering()
    params = [n for n in nodes if isinstance(n, Param)]
    assert len(nodes) == 31 and len(params) == 16
    calls = []
    real = Param.to
    monkeypatch.setattr(
        Param, "to", lambda self, *a, **k: calls.append(self) or real(self, *a, **k)
    )

    assert top.to(dtype=backend.module.int32) is top
    assert len(calls) == len(set(calls)) == len(params)
    for node in nodes:
        if isinstance(node, Buffered):  # its own method, with what was passed down
            assert node.moves == [backend.module.int32]
        elif isinstance(node, Param) and not node.pointer:
            assert node.value.dtype == backend.module.int32

    # A node in the middle passes its own arguments on to the nodes below it
    top.to()
    assert top.q.value.dtype == backend.module.int32
    assert all(n.moves[-1] == backend.module.float32 for n in nodes if isinstance(n, Buffered))
    assert top.a.p.value.dtype == backend.module.float32
    assert len(calls) == 2 * len(params)


def test_to_starts_afresh_after_an_error():
    class Broken(Module):
        def to(self, device=None, dtype=None):
            raise RuntimeError("stop")

    top = Module("top")
    top.bad = Broken("bad")
    top.p = Param("p", 1.0)
    with pytest.raises(RuntimeError, match="stop"):
        top.to(dtype=backend.module.float32)
    del top.bad
    top.to(dtype=backend.module.float32)  # every node is reached again
    assert top.p.value.dtype == backend.module.float32


class Bounded(Module):
    def __init__(self, name="bounded"):
        super().__init__(name)
        self.lo = Param("lo", shape=(), dynamic=True, valid=(0.0, None))
        self.hi = Param("hi", shape=(2,), dynamic=True, valid=(None, [5.0, 6.0]))
        self.box = Param("box", shape=(2,), dynamic=True, valid=([0.0, -1.0], [1.0, 1.0]))
        self.ang = Param("ang", shape=(), dynamic=True, valid=(0.0, 6.0), cyclic=True)

    @forward
    def total(self, lo, hi, box, ang):
        return lo + hi.sum() + box.sum() + ang


@pytest.mark.filterwarnings("ignore::caskade.InvalidValueWarning")
@pytest.mark.parametrize("batch", [(), (4,), (3, 4)])
@pytest.mark.parametrize("scheme", ["array", "list", "dict"])
def test_valid_transforms_take_batched_values(batch, scheme):
    rng = np.random.default_rng(0)
    sim = Bounded()
    sim.lo = rng.uniform(0.1, 3, batch)
    sim.hi = rng.uniform(-3, 4, batch + (2,))
    sim.box = rng.uniform(0, 1, batch + (2,))
    sim.ang = rng.uniform(0, 6, batch)
    natural = backend.to_numpy(sim.get_values())
    assert natural.shape == batch + (6,)

    def flat(values):  # as the array, whichever scheme the values are in
        sim.set_values(values)
        return backend.to_numpy(sim.get_values())

    valid = sim.to_valid(sim.get_values(scheme))
    back = sim.from_valid(valid)
    assert np.allclose(flat(back), natural, atol=1e-5)
    valid = flat(valid)
    assert valid.shape == natural.shape
    assert np.allclose(valid[..., 0], np.log(natural[..., 0]), atol=1e-5)
    assert np.allclose(valid[..., 1:3], np.log(np.array([5.0, 6.0]) - natural[..., 1:3]), atol=1e-5)
    sim.set_values(backend.as_array(natural))

    # Each entry of a batch is brought into its own range
    out = backend.as_array(np.array([[-2.0, 0.5], [0.5, 9.0], [0.2, 0.3]]))
    assert np.allclose(backend.to_numpy(sim.box.from_valid(out)), [[0, 0.5], [0.5, 1], [0.2, 0.3]])
    out = backend.as_array(np.array([-1.0, 7.0, 1.0]))
    assert np.allclose(backend.to_numpy(sim.ang.from_valid(out)), [5.0, 1.0, 1.0])

    with ValidContext(sim):
        result = sim.total(sim.get_values(scheme))
    assert tuple(result.shape) == batch
    assert np.allclose(backend.to_numpy(result), backend.to_numpy(sim.total()), atol=1e-5)


def test_graph_updated_of_a_subclass():
    class Sim(Module):
        def __init__(self):
            super().__init__()
            self.seen = []  # only exists once ``Module.__init__`` has run
            self.child = Module("child")

        def _graph_updated(self):
            super()._graph_updated()
            # each child with whether its attribute is there, the attribute
            # ``child``, and the number of hierarchical children
            links = {key: self.__dict__.get(key) is node for key, node in self.children.items()}
            self.seen.append((links, self.__dict__.get("child", "missing"), len(self.subgraphs)))

    sim = Sim()  # not called before the subclass has set itself up
    assert sim._modules == (sim, sim.child)
    child = sim.child
    # Each change is seen once and whole: the attribute is there with the link
    assert sim.seen == [({"child": True}, child, 0)]
    other, sub = Param("other", 2.0), Module("sub")
    sim.link("other", other)
    assert sim.seen[1:] == [({"child": True, "other": True}, child, 0)]
    assert sim.static_params == (other,)
    sim.child = None  # the attribute has its new value when the child is gone
    assert sim.seen[2:] == [({"other": True}, None, 0)]
    del sim.other
    assert sim.seen[3:] == [({}, None, 0)]
    sim.hierarchical_link("sub", sub)
    assert sim.seen[4:] == [({"sub": True}, None, 1)]
    sim.child = child
    assert sim.seen[5:] == [({"sub": True, "child": True}, child, 1)]


def test_param_order_names_the_holder_of_each_param():
    """Each param is listed under the module that holds it, whatever else is
    linked to it."""

    class Sub(Module):
        def __init__(self, name):
            super().__init__(name)
            self.x0 = Param("x0", 1.0, shape=(), dynamic=True)
            self.q = Param("q", 1.0, shape=(), dynamic=True)

    class Top(Module):
        def __init__(self, first, second):
            super().__init__("top")
            self.first = first
            self.second = second

    first, second = Sub("first"), Sub("second")
    top = Top(first, second)
    assert top.param_order() == "first: x0, first: q, second: x0, second: q"

    # A param that another param points to is still a param of its module
    second.x0 = first.x0  # first.x0 now comes after the pointer in the order of the graph
    assert [p.name for p in top.dynamic_params] == ["q", "x0", "q"]
    assert top.param_order() == "first: q, first: x0, second: q"

    # ... and so is a param that was also put in a collection
    keep = NodeList([first.x0, first.q])  # noqa: F841 (the list is a parent of both)
    assert top.param_order() == "first: q, first: x0, second: q"

    # A param that no module holds, reached through pointers alone, has its own name
    time = Param("time", 0.0, shape=(), dynamic=True)
    first.x0.to_pointer(lambda p: p.time.value, time)
    assert top.param_order() == "first: q, time, second: q"

    # A group to itself is a line to itself
    time.group = 1
    assert top.param_order() == "first: q, second: q\ntime"


def test_param_order_of_params_in_a_collection_or_two_modules():
    class Holder(Module):
        def __init__(self, name, params=None):
            super().__init__(name)
            if params is not None:
                self.extras = params  # becomes a NodeList named "extras"

    a = Param("a", 1.0, shape=(), dynamic=True)
    b = Param("b", 2.0, shape=(), dynamic=True)
    holder = Holder("holder", [a, b])
    # No module has these as a child, the collection that holds them is named
    assert holder.param_order() == "extras: a, extras: b"

    # Held by two modules: the first of them in the order of the graph, every time
    one, two = Holder("one"), Holder("two")
    top = Module("top")
    top.one = one
    top.two = two
    shared = Param("shared", 1.0, shape=(), dynamic=True)
    two.shared = shared
    one.shared = shared
    assert [node.name for node in top.topological_ordering()][:3] == ["top", "one", "two"]
    assert top.param_order() == "one: shared"
    # A module with the param as a child comes before a collection that has it
    top.others = [shared]
    assert top.param_order() == "one: shared"
