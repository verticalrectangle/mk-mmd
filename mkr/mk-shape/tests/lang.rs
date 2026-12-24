//! The language's meaning where it is easy to get wrong, what an edit runs again, and what an error says.
use mk_shape::lang::{Bare, Call, Engine, Handle, Host, Res, Run, Value, Vm};

fn run(source: &str) -> Run {
    Engine::new().run(source, "a.shape", &[], &mut Bare).unwrap_or_else(|e| panic!("{e}"))
}
fn said(source: &str) -> String {
    run(source).name("r").expect("r is given").repr()
}
fn wrong(source: &str) -> Box<mk_shape::lang::Error> {
    Engine::new().run(source, "a.shape", &[], &mut Bare).expect_err("it should fail")
}

#[test]
fn means_what_python_means() {
    for (source, r) in [
        ("r = -7 // 2, -7 % 3, 7.5 // -2, 2 ** -1, 1 / 2, 3 / 1", "(-4, 2, -4.0, 0.5, 0.5, 3.0)"),
        ("a, *b, c = range(5)\nr = a, b, c", "(0, [1, 2, 3], 4)"),
        ("fs = [lambda x, i=i: x + i for i in range(3)]\nr = [f(10) for f in fs]", "[10, 11, 12]"),
        ("fs = [lambda: i for i in range(3)]\nr = [f() for f in fs]", "[2, 2, 2]"),
        ("def f(a, b=[]):\n    b.append(a)\n    return b\nf(1)\nr = f(2)", "[1, 2]"),
        ("def f(*a, k=1, **n):\n    return a, k, n\nr = f(1, 2, k=3, z=4)", "((1, 2), 3, {'z': 4})"),
        ("def f():\n    n = 0\n    def g():\n        nonlocal n\n        n += 1\n        return n\n    g()\n    return g()\nr = f()", "2"),
        ("r = []\nfor i in range(9):\n    if i % 2:\n        continue\n    if i > 5:\n        break\n    r.append(i)\nelse:\n    r = 0", "[0, 2, 4]"),
        ("try:\n    {}['a']\nexcept (IndexError, KeyError) as e:\n    r = 'k'", "'k'"),
        ("x = 3.14159\nr = f'{x:.2f} {x!r:>9} {1000000:,} {5:03d} {0.25:.0%} {\"a\":<3}|'", "'3.14   3.14159 1,000,000 005 25% a  |'"),
        ("r = 1 < 2 < 3, not 0, None or 5, 0 and 1, 1 if [] else 2", "(True, True, 5, 0, 2)"),
        ("def f(x, err=ValueError):\n    raise err(f'{x} 瞳 {{}}')\ntry:\n    f(1)\nexcept ValueError as e:\n    r = str(e)", "'1 瞳 {}'"),
        ("r = sorted({'b': 1, 'a': 2}.items(), key=lambda p: -p[1])", "[('a', 2), ('b', 1)]"),
        ("r = round(2.5), round(-0.125, 2), int(-3.7), 5 // 1.0, True + True", "(2, -0.12, -3, 5.0, 2)"),
        ("a = [1, 2, 3, 4]\na[1:3] = [9]\ndel a[0]\nr = a[::-1], (n := 4), n", "([4, 9], 4, 4)"),
        ("r = 'a-b-c'.split('-', 1), ' x '.strip(), 'ab' * 2", "(['a', 'b-c'], 'x', 'abab')"),
        ("r = f'{255:02x} {-5:04b}', sum([0.1] * 10), (0.1).hex()", "('ff -101', 1.0, '0x1.999999999999ap-4')"),
        ("a = b = [1]\na += [2]\nr = b, a is b", "([1, 2], True)"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
}

#[test]
fn a_record_has_attributes_and_is_one_thing() {
    for (source, r) in [
        ("r = record(a=1, b=2)\ns = r\ns.a += 4\ns.c = 7\nr = r.a, r.c, 'b' in r, r[1]", "(5, 7, True, 2)"),
        ("def Box(w):\n    self = record(w=w)\n    self.area = lambda h: self.w * h\n    return self\nb = Box(3)\nb.w = 4\nr = b.area(2)", "8"),
        ("v = np.array([3.0, 0, 4])\nv.y = 12\nv.x += 1\nv.x -= 1\nr = v.z, v.length, v.normalized().x == 3 / 13, v.cross([0, 0, 1]).tolist(), v.lerp([1, 0, 0], 0.5).tolist()", "(4.0, 13.0, True, [12.0, -3.0, 0.0], [2.0, 6.0, 2.0])"),
        ("V = np.arange(12.0).reshape(4, 3)\nr = [(d.x, d.z) for d in V[1:]]\nfor p in V:\n    if p.x > 5:\n        p.x = 0\n        p.z += 1\nr = r, V[2:].tolist(), V[:, 1][::-1].x, V[::-1, ::-1][0].x", "([(3.0, 5.0), (6.0, 8.0), (9.0, 11.0)], [[0.0, 7.0, 9.0], [0.0, 10.0, 12.0]], 10.0, 12.0)"),
        ("p = record(x=1)\nsetattr(p, 'x', 5)\nr = p.x", "5"),
        ("r = md5(''), md5('a' * 60)[1], md5('tape')[0]", "((3649838548, 78774415, 2550759657, 2118318316), 32671951, 845600570)"),
        ("m = np.eye(4)\nm[:3, 3] = [1, 2, 3]\np = np.array([1.0, 1, 1])\nr = (m @ p).tolist(), moved(m, [p] * 4).tolist()[3]", "([2.0, 3.0, 4.0], [2.0, 3.0, 4.0])"),
        ("def Ex(n):\n    self = record(n=n)\n    self.__add__ = lambda o: Ex(f'({n} + {o.n if hasattr(o, \"n\") else o})')\n    self.__rmul__ = lambda o: Ex(f'{o} * {n}')\n    self.__neg__ = lambda: Ex('-' + n)\n    return self\nr = (-(2 * Ex('x') + 1)).n", "'-(2 * x + 1)'"),
        ("p = record(x=1, y=2)\nx, y = p\nr = x, y, record(p, y=5), p, getattr(p, 'z', 0)", "(1, 2, record(x=1, y=5), record(x=1, y=2), 0)"),
        ("def Box(d):\n    self = record(d=d)\n    self.__getitem__ = lambda k: self.d[k] * 2\n    self.__setitem__ = lambda k, v: self.d.update({k: v})\n    self.__contains__ = lambda k: k in self.d\n    self.__len__ = lambda: len(self.d)\n    self.__iter__ = lambda: iter(self.d)\n    return self\nb = Box({'a': 1})\nr = [b['a'], 'a' in b, 'd' in b, 'd' not in b, len(b), bool(b), 1 if Box({}) else 0]\nb['c'] = 4\nb['a'] += 1\nr = r, list(b), b['a'], [k for k in b if b[k] > 8]", "([2, True, False, True, 1, True, 0], ['a', 'c'], 6, [])"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
    assert!(wrong("r = record(width=1)\nr.widht\n").hint.is_some());
}

#[test]
fn the_older_streams_and_the_rest_are_theirs() {
    for (source, r) in [
        ("import random\ng = random.Random(3)\nr = g.random(), g.randint(1, 6), g.choice('abc'), g.sample(range(9), 3), g.uniform(1, 2)", "(0.23796462709189137, 5, 'a', [5, 7, 8], 1.580852084350056)"),
        ("g = np.random.RandomState(3)\nr = float(g.rand()), g.randint(0, 9, 3).tolist(), g.normal(), g.permutation(4).tolist()", "(0.5507979025745755, [3, 8, 8], 0.9805538702908831, [0, 3, 1, 2])"),
        ("r = crc32('a:b'), list(pairwise([1, 2, 3])), list(combinations('abc', 2))", "(809608712, [(1, 2), (2, 3)], [('a', 'b'), ('a', 'c'), ('b', 'c')])"),
        ("import colorsys\nr = colorsys.rgb_to_hls(0.2, 0.4, 0.6), colorsys.hls_to_rgb(0.6, 0.4, 0.5), colorsys.rgb_to_hsv(0.9, 0.4, 0.6)", "((0.5833333333333334, 0.4, 0.49999999999999994), (0.19999999999999996, 0.36, 0.6000000000000001), (0.9333333333333333, 0.5555555555555556, 0.9))"),
        ("a = np.arange(12.0).reshape(3, 4)\nr = np.apply_along_axis(lambda v: v - v[0], 0, a).tolist()[1], np.apply_along_axis(sum, 1, a).tolist()", "([4.0, 4.0, 4.0, 4.0], [6.0, 22.0, 38.0])"),
        ("a = np.sin(np.arange(30.0)).reshape(5, 6)\nb = spectral(a, np.exp(-np.fft.fftfreq(5) ** 2)[:, None] * np.ones(6))\nc = spectral(a, np.exp(-np.fft.fftfreq(5) ** 2))\nr = bool(abs(b - c).max() < 1e-14), round(float(c[1, 2]), 12)", "(True, 0.987663416332)"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
}

/// Every line of these is Python's, and so is every answer (run under CPython 3.14).
#[test]
fn classes_are_pythons() {
    let source = r#"
import copy
from dataclasses import dataclass, field, replace

pts = lambda: 'outer'

class Shape:
    """A form."""
    N = 3
    SIDES = [N, N + 1]

    def __init__(self, r, *, name='s'):
        self.r = r
        self.name = name

    def pts(self, k=N):
        return self.r * k, pts()

    @property
    def area(self):
        return self.r ** 2

    @staticmethod
    def twice(x):
        return 2 * x

    @classmethod
    def unit(cls, **kw):
        return cls(1, **kw)

    def __call__(self, x):
        return x + self.r

    def __repr__(self):
        return f'Shape({self.r})'

class Ball(Shape):
    N = 5

    def __init__(self, r, g):
        super().__init__(r, name='ball')
        self.g = g

    def pts(self, k=1):
        return ('ball',) + super().pts(k)

    def __len__(self):
        return self.g

    def __eq__(self, o):
        return isinstance(o, Ball) and self.r == o.r

@dataclass
class P:
    x: float
    y: float = 2.0
    tags: list = field(default_factory=list)
    KIND: ClassVar[str] = 'p'

    def __post_init__(self):
        self.sum = self.x + self.y

    def moved(self, d):
        return replace(self, x=self.x + d)

@dataclass(eq=False, repr=False)
class Q(P):
    z: 'np.ndarray | None' = None

@dataclass(eq=False)
class E:
    x: int

class R(NamedTuple):
    a: int
    b: int = 7

def walk(n):
    if n < 0:
        return
    for i in range(n):
        yield i
        if i == 2:
            return
    yield from (10, 11)
"#;
    for (ask, r) in [
        ("s = Shape(2)\nr = s.r, s.pts(), s.area, s.twice(4), Shape.twice(5), Shape.unit().r, s(10), Shape.SIDES", "(2, (6, 'outer'), 4, 8, 10, 1, 12, [3, 4])"),
        ("b = Ball(3, 0)\nf = b.pts\nr = b.pts(), f(2), b.N, b.name, b.area, bool(b), len(b), b == Ball(3, 9), b != Shape(3), Ball.unit(g=4).g",
         "(('ball', 3, 'outer'), ('ball', 6, 'outer'), 5, 'ball', 9, False, 0, True, True, 4)"),
        ("b = Ball(3, 1)\nr = isinstance(b, Shape), isinstance(b, (int, Ball)), isinstance(Shape(1), Ball), isinstance(3, Shape), type(b).__name__, type(b) is Ball, b.__class__.N",
         "(True, True, False, False, 'Ball', True, 5)"),
        ("s = Shape(1)\ns.N = 9\nShape.N = 4\nr = s.N, Shape(0).N, f'{s} {s!r}', str(s)", "(9, 4, 'Shape(1) Shape(1)', 'Shape(1)')"),
        ("p, q = P(1.0), P(1.0, tags=[3])\np.tags.append(1)\nr = p, P(1.0).tags, q.moved(2).x, q.sum, P(1.0) == P(1.0), P(1.0) == P(1.5), P.KIND, hasattr(p, 'z')",
         "(P(x=1.0, y=2.0, tags=[1]), [], 3.0, 3.0, True, False, 'p', False)"),
        ("a, b = Q(1.0, z=5), Q(1.0)\nr = a.z, a.y, b.z, Q(1.0) == Q(1.0), a.moved(1).z", "(5, 2.0, None, True, 5)"),
        ("a, b = E(1), E(1)\nr = a == b, a == a, {a: 1, b: 2}[b]", "(False, True, 2)"),
        ("t = R(1)\nx, y = t\nr = x, y, t[1], t.b, R(1) == R(1, 7), len(t), {R(1): 'k'}[R(1)]", "(1, 7, 7, 7, True, 2, 'k')"),
        ("log = []\ndef f(k):\n    try:\n        try:\n            return [1, 2][k]\n        except IndexError:\n            log.append('no')\n        finally:\n            log.append(k)\n    finally:\n        log.append('end')\n    return -1\nr = f(1), f(5), log, [hasattr(x, '__len__') for x in ([1], 2.0, 'a', (1,), np.zeros(2), {})]",
         "(2, -1, [1, 'end', 'no', 5, 'end'], [True, False, True, True, True, True])"),
        ("c = Counter('abcab')\nc['a'] += 2\nc.update({'z': 1})\nr = c['q'], len(c), 'q' in c, c.most_common(2), list(c.elements())[:5], c['z']", "(0, 4, False, [('a', 4), ('b', 2)], ['a', 'a', 'a', 'a', 'b'], 1)"),
        ("s, f = slice(1, None, 2), functools.partial(max, 3, key=lambda x: -x)\nr = s.start, s.stop, s.step, f(5, 2), list(itertools.repeat(7, 3)), list(itertools.chain.from_iterable([(1, 2), [3]])), range(2, 9).stop", "(1, None, 2, 2, [7, 7, 7], [1, 2, 3], 9)"),
        ("r = dict.fromkeys('abca'), list(dict.fromkeys([3, 1, 3], 0).items())", "({'a': None, 'b': None, 'c': None}, [(3, 0), (1, 0)])"),
        ("D = {'a': 1}\ndef twice(x):\n    return 2 * x\nclass H:\n    D = D\n    D2 = {**D, 'b': 2}\n    twice = staticmethod(twice)\n    def d(self):\n        return D is self.D, self.D2\nr = H().d(), H().twice(4), [f.name for f in fields(P)]", "((True, {'a': 1, 'b': 2}), 8, ['x', 'y', 'tags'])"),
        ("a, b, c = np.zeros(2) > 1, np.zeros(2), np.arange(3)\nr = a.dtype == bool, b.dtype == bool, b.dtype == float, c.dtype == int, c.dtype != float, a.dtype == np.float64, b.dtype in (bool, np.float64), np.divmod(np.array([7, -7]), 3)[0].tolist()", "(True, False, True, True, True, False, True, [2, -3])"),
        ("r = list(walk(5)), list(walk(-1)), [*walk(1)]", "([0, 1, 2], [], [0, 10, 11])"),
        ("a = [1, [2], np.zeros(2)]\na.append(a[1])\nb = copy.deepcopy(a)\nb[1].append(3)\nb[2][0] = 5\nr = a[1], b[3], a[2].tolist(), copy.copy(a)[1] is a[1]", "([2], [2, 3], [0.0, 0.0], True)"),
        ("d = defaultdict(list)\nd['a'].append(1)\nd['a'].append(2)\nr = d, 'b' in d, d.get('b'), len(d)", "({'a': [1, 2]}, False, None, 1)"),
        ("V = namedtuple('V', 'x y', defaults=(0,))\nr = V(3).y, V(1, 2) == V(1, 2), V(1, 2).x", "(0, True, 1)"),
    ] {
        assert_eq!(said(&format!("{source}\n{ask}")), r, "{ask}");
    }
    assert!(wrong("r = np.zeros(2).dtype == np.uint8\n").message.contains("uint8"));
    assert!(wrong(&format!("{source}\nr = Shape(1).area2\n")).hint.is_some());
}

#[test]
fn lanes_and_spectra_are_numpys() {
    for (source, r) in [
        ("a = np.array([[5, 1, 4], [2, 9, 0]])\nk = np.argsort(a, axis=1)[:, :2]\nb = np.zeros((2, 3), bool)\nnp.put_along_axis(b, k, True, axis=1)\nr = np.take_along_axis(a, k, axis=1).tolist(), b.tolist(), np.take_along_axis(a, np.array([[1, 0, 1]]), axis=0).tolist()", "([[1, 4], [0, 2]], [[False, True, True], [True, False, True]], [[2, 1, 0]])"),
        ("a = np.array([7, 3, 9, 1, 5])\nk = np.argpartition(a, 2)\nr = sorted(a[k[:2]].tolist()), int(a[k[2]])", "([1, 3], 5)"),
        ("a = np.zeros((3, 3), int)\na[np.ix_([0, 2], [1, 2])] = 4\nr = a.tolist(), np.fromiter((len(s) for s in ('a', 'bcd')), dtype=np.int64, count=2).tolist()", "([[0, 4, 4], [0, 0, 0], [0, 4, 4]], [1, 3])"),
        ("r = np.round(np.unwrap([0.0, 3.0, 6.0, 9.5 - 6.3, 0.1, -3.5]), 9).tolist(), np.round(wrapped(np.array([4.0, -4.0, 1.0])), 9).tolist()", "([0.0, 3.0, 6.0, 3.2, 0.1, 2.783185307], [-2.283185307, 2.283185307, 1.0])"),
        ("a = np.array([[1.0, 2, 0, 4, 1], [0, 1, 5, 2, 2]])\nre, im = rfft(a)\nr = np.round(re, 9).tolist(), np.round(im, 9).tolist(), (np.round(irfft(re, im, 5), 9) + 0.0).tolist(), (np.round(irfft(re, im, 8), 9) + 0.0).tolist()", "([[8.0, -1.309016994, -0.190983006], [10.0, -4.736067977, -0.263932023]], [[0.0, 1.400084493, -4.392011317], [0.0, -0.812299241, 3.440954801]], [[1.0, 2.0, 0.0, 4.0, 1.0], [0.0, 1.0, 5.0, 2.0, 2.0]], [[0.625, 1.619096821, 0.697724628, -0.114101441, 1.279508497, 2.576908838, 1.397766875, -0.081904218], [0.0, -0.303869571, 1.519057816, 3.091060721, 2.368033989, 1.08339217, 1.112908195, 1.129416679]])"),
        ("a = np.array([[1.0, 2], [3, 5], [4, 4]])\nre, im = rfft(a, n=4, axis=0)\nr = np.round(re, 9).tolist(), (np.round(irfft(re, im, axis=0), 9) + 0.0).tolist()", "([[8.0, 11.0], [-3.0, -2.0], [2.0, 1.0]], [[1.0, 2.0], [3.0, 5.0], [4.0, 4.0], [0.0, 0.0]])"),
        ("re = np.array([[1.0, 2, 3], [0, 1, 0], [2, 0, 1], [1, 1, 1]])\nim = np.array([[0.0, 1, 2], [1, 0, 1], [3, 1, 0], [0, 2, 1]])\nr = (np.round(irfft2(re, im, s=(4, 4)), 9) + 0.0).tolist(), irfft2(re, im, (4, 5)).shape", "([[1.0625, -0.5625, 0.0625, 0.4375], [0.5, -0.25, -0.5, -0.25], [0.3125, -0.0625, 0.3125, -0.0625], [0.125, -0.125, 0.125, -0.125]], (4, 5))"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
}

#[test]
fn arrays_are_numpys() {
    for (source, r) in [
        ("a = np.arange(12).reshape(3, 4)\nr = a[1:, ::2].tolist(), a[:, -1].tolist(), a[[0, 2], 1].tolist()", "([[4, 6], [8, 10]], [3, 7, 11], [1, 9])"),
        ("a = np.zeros(4)\nb = a[1:3]\nb += 2\nr = a.tolist()", "[0.0, 2.0, 2.0, 0.0]"),
        ("a = np.arange(3)\nr = (a[:, None] * a).tolist()", "[[0, 0, 0], [0, 1, 2], [0, 2, 4]]"),
        ("a = np.array([3.0, 1.0, 2.0])\na[a > 1.5] = 0\nr = a.tolist(), a.argmin()", "([0.0, 1.0, 0.0], 0)"),
        ("a = np.array([[1, 2], [3, 4]])\nr = a.sum(), a.sum(axis=0).tolist(), a.mean(1).tolist(), (a @ a).tolist()", "(10, [4, 6], [1.5, 3.5], [[7, 10], [15, 22]])"),
        ("r = (np.array([1, 2]) / 0).tolist(), np.isnan(np.array([0.0]) / 0).tolist()", "([inf, inf], [True])"),
        ("r = np.linalg.norm([[3, 4], [6, 8]], axis=1).tolist(), np.cross([1, 0, 0], [0, 1, 0]).tolist()", "([5.0, 10.0], [0, 0, 1])"),
        ("g = np.random.default_rng(7)\nr = g.random(), int(g.integers(0, 100))", "(0.625095466604667, 68)"),
        ("a = np.zeros(3)\nnp.maximum([1, 2, 3], 2, out=a)\nb = np.divide([1.0, 2, 3], [0, 1, 2], out=np.ones(3), where=np.array([0, 1, 1]) > 0)\nr = a.tolist(), b.tolist()", "([2.0, 2.0, 3.0], [1.0, 2.0, 1.5])"),
        ("a = np.zeros((2, 2, 4))\nb = a[..., :3].reshape(-1, 3)\nb[1, 2] = 5\na[:, 1].reshape(2, 2, 2)[1, 1, 0] = 3\na[:, 0].reshape(4, 2)[:] = 9\na[..., 1].ravel()[0] = 9\na.T.reshape(-1)[0] = 9\nr = a.reshape(-1).tolist()", "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0]"),
        ("x = np.array([0.0, 1, 2, 3])\nr = np.round(np.polyfit(x, 2 * x ** 2 - x + 3, 2), 9).tolist(), np.polyval([2, -1, 3], 2.0), int(np.gcd.reduce([12, 18, 30]))", "([2.0, -1.0, 3.0], 9.0, 6)"),
        ("r = np.asarray(0.5).dtype == float, np.asarray(2).ndim, np.asarray(True).shape, hasattr(0.5, 'dtype')", "(True, 0, (), False)"),
        ("a = np.arange(6)\nr = np.where(a > 3)[0].tolist(), np.unique([3, 1, 3]).tolist(), a[..., -2:].tolist()", "([4, 5], [1, 3], [4, 5])"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
}

/// Which lines of the second source run after the first.
fn again(first: &str, second: &str) -> Vec<u32> {
    let mut e = Engine::new();
    e.run(first, "a.shape", &[], &mut Bare).unwrap();
    e.run(second, "a.shape", &[], &mut Bare).unwrap().steps.iter().filter(|s| s.ran).map(|s| s.line).collect()
}

#[test]
fn an_edit_runs_what_it_reaches() {
    let a = "a = [1]\nb = 5\ndef f(x):\n    return x + b\nc = f(1)\nd = a + [2]\n";
    assert_eq!(again(a, a), [] as [u32; 0]);
    assert_eq!(again(a, &a.replace("b = 5", "b = 6")), [2, 5], "f reads b when it is called");
    assert_eq!(again(a, &a.replace("b = 5", "b = 2 + 3")), [2], "the same number stops the edit there");
    assert_eq!(again(a, &format!("# more\n\n{a}")), [] as [u32; 0], "moved lines are the same lines");
    assert_eq!(again(a, &a.replace("[2]", "[3]")), [6]);
}

#[test]
fn a_changed_thing_and_its_changer_run_together() {
    let a = "a = []\nb = 1\na.append(b)\nc = len(a)\n";
    let mut e = Engine::new();
    e.run(a, "a.shape", &[], &mut Bare).unwrap();
    let r = e.run(&a.replace("b = 1", "b = 2"), "a.shape", &[], &mut Bare).unwrap();
    assert_eq!(r.name("a").unwrap().repr(), "[2]", "not [1, 2]");
    let r = e.run("a = []\nb = 1\nc = len(a)\n", "a.shape", &[], &mut Bare).unwrap();
    assert_eq!(r.name("c").unwrap().repr(), "0", "the append is gone");
    let g = "g = np.random.default_rng(1)\nx = g.random()\ny = g.random()\nk = 1\n";
    let mut e = Engine::new();
    let first = e.run(g, "a.shape", &[], &mut Bare).unwrap().name("y").unwrap().repr();
    let r = e.run(&g.replace("y = g.random()", "y = g.random() * 1"), "a.shape", &[], &mut Bare).unwrap();
    assert_eq!(r.name("y").unwrap().repr(), first, "a stream is drawn from its start");
}

#[test]
fn a_failed_run_is_forgotten() {
    let mut e = Engine::new();
    let a = "a = []\na.append(1)\nb = a[0]\n";
    e.run(a, "a.shape", &[], &mut Bare).unwrap();
    e.run(&a.replace("a[0]", "a[5]"), "a.shape", &[], &mut Bare).unwrap_err();
    assert_eq!(e.run(a, "a.shape", &[], &mut Bare).unwrap().name("a").unwrap().repr(), "[1]");
}

#[test]
fn an_error_says_where_and_what() {
    let e = wrong("height = 3\ndef f(x):\n    return x + heigth\nf(1)\n");
    assert_eq!((&*e.kind, e.at[0].line, e.at[0].col), ("NameError", 3, 16));
    assert!(e.hint.as_deref().is_some_and(|h| h.contains("height")), "{e}");
    assert_eq!(e.at.last().unwrap().line, 4, "the call that led there");
    let e = wrong("a = np.zeros((3, 2))\nb = np.zeros(4)\nc = a + b\n");
    assert_eq!(e.at[0].line, 3);
    assert!(e.values.iter().any(|v| v.0 == "a") && e.values.iter().any(|v| v.0 == "b"), "{e}");
    let e = wrong("a = (1,\nb = 2\nc = = 3");
    assert_eq!(&*e.kind, "SyntaxError");
    assert_eq!(wrong("with A:\n    pass\n").at[0].line, 1);
}

#[test]
fn nothing_runs_away() {
    let mut e = Engine::new();
    e.budget.steps = 100_000;
    e.budget.memory = 1 << 20;
    for source in ["while True:\n    pass\n", "def f():\n    return f()\nf()\n", "a = np.zeros(10 ** 9)\n", "a = [0] * 10 ** 12\n", "a = 'x' * 10 ** 12\n", "a = list(range(10 ** 12))\n", "a = 7 ** 10 ** 9\n"] {
        assert!(e.run(source, "a.shape", &[], &mut Bare).is_err(), "{source}");
    }
}

/// Keeps what it was told.
#[derive(Default)]
struct Told {
    t: f64,
    log: Vec<String>,
}
impl Host for Told {
    fn functions(&self) -> &[&str] {
        &["paint"]
    }
    fn call(&mut self, _: &mut Vm, name: &str, call: &Call) -> Res<Value> {
        self.log.push(format!("{name} {} {:?}", call.args[0].repr(), call.at.name));
        Ok(call.args[0].clone())
    }
    fn constant(&mut self, name: &str) -> Option<Value> {
        (name == "t").then(|| self.t.into())
    }
    fn source(&mut self, name: &str) -> Option<(String, String)> {
        (name == "wheel").then(|| ("def turn(a):\n    return a * t\nsize = 2\n".into(), "wheel.shape".into()))
    }
    fn stands(&mut self, _: u64) {
        self.log.push("stands".into());
    }
}

#[test]
fn a_moment_runs_what_moves() {
    let source = "import wheel\nbody = paint(1)\nw = paint(wheel.turn(3))\nn = wheel.size\n";
    let (mut e, mut host) = (Engine::new(), Told { t: 1.0, ..Told::default() });
    let r = e.run(source, "a.shape", &[], &mut host).unwrap();
    assert!(r.reads("w", "t") && !r.reads("body", "t") && !r.reads("n", "t"));
    host.log.clear();
    host.t = 2.0;
    let r = e.run(source, "a.shape", &[], &mut host).unwrap();
    assert_eq!(r.name("w").unwrap().repr(), "6.0");
    assert_eq!(host.log.iter().filter(|l| l.starts_with("paint")).collect::<Vec<_>>(), ["paint 6.0 Some(\"w\")"]);
}

#[test]
fn a_parameter_is_given_from_outside() {
    let source = "h = param(2.0, 1, 3, \"height\")\nr = h * 2\ns = 1\n";
    let mut e = Engine::new();
    let r = e.run(source, "a.shape", &[], &mut Bare).unwrap();
    assert_eq!((r.params[0].low, r.params[0].high, &*r.params[0].note), (Some(1.0), Some(3.0), "height"));
    let r = e.run(source, "a.shape", &[("h".into(), 2.5.into())], &mut Bare).unwrap();
    assert_eq!(r.name("r").unwrap().repr(), "5.0");
    assert_eq!(r.steps.iter().map(|s| s.ran).collect::<Vec<_>>(), [true, true, false]);
    let e = e.run("paint(1)\n", "a.shape", &[], &mut Told::default());
    assert!(e.is_ok());
}

/// One mesh, whose points are made anew each time they are asked for.
struct Mesh(Vec<f64>);
impl Host for Mesh {
    fn functions(&self) -> &[&str] {
        &["mesh"]
    }
    fn call(&mut self, _: &mut Vm, _: &str, _: &Call) -> Res<Value> {
        Ok(Handle::new("mesh", 1, std::sync::Arc::new(())).into())
    }
    fn attr(&mut self, _: &Handle, name: &str) -> Res<Option<Value>> {
        Ok((name == "points").then(|| mk_shape::lang::Array::floats(self.0.clone(), &[2, 2]).into()))
    }
    fn set_attr(&mut self, _: &Handle, _: &str, v: Value) -> Res<()> {
        self.0 = v.numbers("points")?;
        Ok(())
    }
}

#[test]
fn an_array_of_a_host_is_written_back() {
    let mut mesh = Mesh(vec![1.0, 2.0, 3.0, 4.0]);
    Engine::new().run("m = mesh()\nm.points[0, 1] = 9\nm.points[:, :1] *= 2\nm.points[1] += 1\nm.points += [10, 0]\nm.points *= 2\n", "a.shape", &[], &mut mesh).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(mesh.0, [24.0, 18.0, 34.0, 10.0]);
}

#[test]
fn what_only_holds_itself_is_freed() {
    let closures = "k = 1\ndef Box(a):\n    self = record(a=a)\n    self.sum = lambda: self.a.sum()\n    def deep(n):\n        return self.a[0] if n == 0 else deep(n - 1)\n    self.first = deep(3)\n    return self\nb = Box(np.ones(1000000) * k)\nr = b.sum()\n";
    let class = "k = 1\nclass Base:\n    ALL = []\n    def keep(self):\n        self.ALL.append(self)\nclass Box(Base):\n    def __init__(self, a):\n        self.a = a\n        self.me = self\n        self.how = self.sum\n        self.by = defaultdict(self.sum)\n        self.keep()\n    def sum(self):\n        return self.a.sum()\nb = Box(np.ones(1000000) * k)\nr = b.how()\n";
    for source in [closures, class] {
        let mut e = Engine::new();
        e.budget.memory = 512 << 20;
        // each holds 8 MB: unfreed, the budget would be gone after 64
        for i in 0..300 {
            let r = e.run(&source.replace("k = 1", &format!("k = {i}")), "a.shape", &[], &mut Bare).unwrap_or_else(|e| panic!("{i}: {e}"));
            assert_eq!(r.name("r").unwrap().number(), Some(i as f64 * 1e6), "what is alive stays");
            if i % 100 == 50 {
                e = Engine::new();
                e.budget.memory = 512 << 20;
            }
        }
    }
}

#[test]
fn a_cached_result_goes_with_what_it_read() {
    let source = "k = 2\nn = [0]\n@cached\ndef f(x, y=1):\n    n[0] += 1\n    return x * k + g()\ndef g():\n    return k\na = f(1) + f(1) + f(1, y=2)\nb = f(1)\n";
    let mut e = Engine::new();
    let r = e.run(source, "a.shape", &[], &mut Bare).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((r.name("a").unwrap().repr(), r.name("n").unwrap().repr()), ("12".into(), "[2]".into()));
    let r = e.run(&source.replace("k = 2", "k = 3"), "a.shape", &[], &mut Bare).unwrap();
    assert_eq!((r.name("a").unwrap().repr(), r.name("b").unwrap().repr()), ("18".into(), "6".into()));
    // the statement hangs on what the kept result read
    let r = e.run(&source.replace("k = 2", "k = 4"), "a.shape", &[], &mut Bare).unwrap();
    assert_eq!(r.name("b").unwrap().repr(), "8");
    let source = "@cached\ndef f(x):\n    return paint(x)\na = f(1)\nb = f(1)\n";
    let mut host = Told::default();
    Engine::new().run(source, "a.shape", &[], &mut host).unwrap();
    assert_eq!(host.log.len(), 2, "what a host does is done for each");
    // a call that only answers is asked once; a thing of the host's in the answer is made for each
    let source = "@cached\ndef f(x):\n    return maths.twice(x)\n@cached\ndef g(x):\n    return maths.thing(x)\na = f(2) + f(2)\ng(1)\ng(1)\n";
    let mut host = Maths(Vec::new());
    let mut e = Engine::new();
    let r = e.run(source, "a.shape", &[], &mut host).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((r.name("a").unwrap().repr(), host.0.join(" ")), ("8".into(), "twice thing thing".into()));
    e.run(source, "a.shape", &[], &mut host).unwrap();
    assert_eq!(host.0.len(), 3, "and what stands asks nothing");
}

/// `maths.twice(x)` answers, `maths.thing(x)` makes something.
struct Maths(Vec<String>);
impl Host for Maths {
    fn functions(&self) -> &[&str] {
        &[]
    }
    fn call(&mut self, _: &mut Vm, _: &str, _: &Call) -> Res<Value> {
        unreachable!("it has no functions")
    }
    fn constant(&mut self, name: &str) -> Option<Value> {
        (name == "maths").then(|| Handle::new("maths", 0, std::sync::Arc::new(())).into())
    }
    fn method(&mut self, _: &mut Vm, _: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        self.0.push(name.to_owned());
        Ok(Some(if name == "twice" { (call.args[0].whole().unwrap() * 2).into() } else { Handle::new("thing", 1, std::sync::Arc::new(())).into() }))
    }
    fn answers(&self, _: &Handle, _: &str) -> bool {
        true
    }
}

#[test]
fn a_watched_dict_tells_what_is_read() {
    use std::cell::RefCell;
    use std::rc::Rc;
    #[derive(Debug, Default)]
    struct Seen(RefCell<Vec<String>>);
    impl mk_shape::lang::Watch for Seen {
        fn key(&self, k: &mk_shape::lang::Value) {
            self.0.borrow_mut().push(k.repr());
        }
        fn all(&self) {
            self.0.borrow_mut().push("all".into());
        }
    }
    struct With(mk_shape::lang::Value);
    impl Host for With {
        fn functions(&self) -> &[&str] {
            &[]
        }
        fn call(&mut self, _: &mut mk_shape::lang::Vm, _: &str, _: &mk_shape::lang::Call) -> mk_shape::lang::Res<mk_shape::lang::Value> {
            unreachable!("it has no functions")
        }
        fn constant(&mut self, name: &str) -> Option<mk_shape::lang::Value> {
            (name == "d").then(|| self.0.clone())
        }
    }
    for (source, told) in [
        ("x = d['a'], d.get('z', 1), 'y' in d", "'a' 'z' 'y'"),
        ("for k in d:\n    x = k", "all"),
        ("x = {**d}['a']", "all"),
        ("x = dict(d).get('b')", "all"),
        ("x = len(d), bool(d), d == {'a': 1}, repr(d)", ""),
        ("c = copy.deepcopy(d)\nx = c['b']", "'b'"),
    ] {
        let seen = Rc::new(Seen::default());
        let mut d = mk_shape::lang::Dict::default();
        d.set("a".into(), 1i64.into()).unwrap();
        d.set("b".into(), 2i64.into()).unwrap();
        d.watch = Some(seen.clone());
        Engine::new().run(source, "a.shape", &[], &mut With(d.into())).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(seen.0.borrow().join(" "), told, "{source}");
    }
}

/// A function called often is run as typed code: every call after that gives what the first ones gave, bits, kinds and errors.
#[test]
fn typed_code_gives_what_the_interpreter_gives() {
    let head = "V = np.array([0.3, -1.2, 2.0])\nK = 0.75\ndef lean(v, axis, c, s):\n    return v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))\nw = record(a=1.5, n=3, p=V, name='x', none=None, inner=record(q=(1.0, 2.0)))\nw.f = lambda x, y=2.0: x * y + w.a\ntable = [0.5, 1.5, 4.0]\nd = {'a': 2.5, 'n': 4}\n";
    let args = "[(0.5, 2), (-0.5, 3), (0.0, 0), (2.0, -1), (-0.0, 1), (3.25, 2), (1e300, 5), (7, 2.5)]";
    for f in [
        "def f(x, n):\n    t = min(1.0, max(0.0, (x - 0.1) / (0.9 - 0.1)))\n    return t * t * (3.0 - 2.0 * t)",
        "def f(x, n):\n    return x / n, x // 2.0, x % 0.7, n ** 2, x ** 2, abs(x) ** 0.5, -x",
        "def f(x, n):\n    if x < 0:\n        x = -x\n    elif x > 2 and n != 5:\n        return None\n    return math.sin(x) + math.hypot(x, 1.0), n * 2, x == 0.5",
        "def f(x, n):\n    s = 0.0\n    for i in range(6):\n        if i == n:\n            continue\n        if s > 20.0:\n            break\n        s += x * i\n    return s",
        "def f(x, n):\n    lo, hi = 0.0, 4.0\n    for _ in range(40):\n        m = 0.5 * (lo + hi)\n        if m * m < abs(x):\n            lo = m\n        else:\n            hi = m\n    return lo, hi",
        "def f(x, n):\n    a = lean(V, np.array([0.0, x, 1.0]), math.cos(K), math.sin(K))\n    return a, a.length, a.x, a[2], (a - V * x + 1.0).normalized()",
        "def f(x, n):\n    p = V.lerp(w.p * 2, x)\n    q, r = w.inner.q\n    return p / 3, w.f(x), w.f(x, y=q), r",
        "def f(x, n):\n    y = table[n] if 0 <= n < 3 else d['a']\n    return y + d['n'], table[int(abs(x)) % 3]",
        "def f(x, n):\n    a, b = x, n\n    a, b = b, a\n    return a, b, not a, (x or 1.5), max(x, 1), min(n, 2, 3)",
        "def f(x, n):\n    i = 0\n    while i < 5 and x + i < 4:\n        i += 1\n    return i, float(i), x is None, w.none is None",
        "def f(x, n):\n    return V, x",
        "def f(x, n):\n    p = V * x\n    q = p\n    return p, q",
        "def f(x, n):\n    return math.sqrt(x)",
        "def f(x, n):\n    def g(y):\n        return y * x\n    return g(2.0)",
    ] {
        let source = format!("{head}{f}\ndef safe(a):\n    try:\n        return repr(f(*a))\n    except Exception as e:\n        return 'error ' + str(e)\nargs = {args}\nrows = [[safe(a) for a in args] for _ in range(50)]\nr = [(a, x, y) for row in rows for a, x, y in zip(args, rows[0], row) if x != y]");
        assert_eq!(said(&source), "[]", "{f}");
    }
    // a point it gives is a new one each time, one it was given is not
    let r = said(&format!("{head}def f(x):\n    return V * x\ndef g(x):\n    return V\na = [f(2.0) for _ in range(60)]\na[-1][0] = 9.0\nb = [g(1.0) for _ in range(60)]\nr = a[-2][0], b[-1] is V, b[0] is V"));
    assert_eq!(r, "(0.6, True, True)");
    // what it reads changes between calls
    let r = said(&format!("{head}def f(x):\n    return x * w.a + K\na = [f(1.0) for _ in range(60)]\nw.a = 2.0\nb = f(1.0)\nw.a = 'x'\ntry:\n    f(1.0)\nexcept Exception as e:\n    c = 'told'\nr = a[-1], b, c"));
    assert_eq!(r, "(2.25, 2.75, 'told')");
}

#[test]
fn searches_arrays_that_do_not_rise_as_numpy_does() {
    for (source, r) in [
        ("r = np.searchsorted([0.0, 0.4, 0.795, 0.77, 0.784, 1.0], [0.78, 0.79, 0.775, 0.2]).tolist()", "[4, 5, 4, 1]"),
        ("r = np.searchsorted([3.0, 1.0, 2.0, 0.0, 5.0], [2.0, 1.0, 4.0], side='right').tolist()", "[4, 2, 4]"),
        ("r = np.interp([0.78, 0.79, 0.775, 0.2], [0.0, 0.4, 0.795, 0.77, 0.784, 1.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).tolist()", "[1.962025316455696, 1.9873417721518987, 1.9493670886075949, 0.5]"),
        ("r = np.digitize([0.5, 2.0, 9.0], [3.0, 2.0, 1.0]).tolist()", "[3, 1, 0]"),
        ("r = np.digitize([0.5, 2.0, 9.0], [3.0, 2.0, 1.0], right=True).tolist()", "[3, 2, 0]"),
    ] {
        assert_eq!(said(source), r, "{source}");
    }
    assert!(wrong("np.digitize([1.0], [1.0, 3.0, 2.0])").to_string().contains("monotonically"));
}

/// Each layout has a loop of its own there, and sums in another order.
#[test]
fn multiplies_tables_to_numpys_last_bit() {
    let given = "A, B, v = np.array([[-0.8287, -0.5264, 0.6025], [0.1643, -0.8117, -0.1337], [-0.0419, -0.6805, 0.4692], [-0.7727, -0.2175, 0.0335], [-0.1387, 0.1736, 0.4757], [0.9125, -0.4316, 0.2971], [0.3924, -0.4146, -0.997]]), np.array([[0.9469, -0.4032, -0.372, 0.7834, 0.1703], [-0.0574, 0.5466, -0.9393, 0.4139, -0.2515], [-0.8183, 0.321, 0.8629, -0.5856, 0.2602]]), np.array([-0.4037, 0.4835, 0.4443])\nC, w = np.array([[-0.5626, 0.6598, 0.3153, 0.3656, 0.6402, -0.1429, 0.5174, 0.757, -0.7954, 0.6995, -0.2121], [-0.0406, -0.7073, 0.3969, -0.416, 0.7423, -0.4493, 0.1236, -0.2007, 0.2258, -0.6067, -0.6394], [0.4937, 0.5044, 0.134, 0.8422, -0.5884, 0.7018, -0.662, 0.9287, 0.2474, 0.2138, 0.9411], [0.5741, 0.5798, -0.8918, -0.2614, -0.8302, -0.6129, -0.5723, 0.7173, -0.7465, -0.4065, -0.0143], [0.6989, 0.9305, 0.4163, -0.5726, 0.09, 0.4119, -0.8962, 0.3598, -0.2634, 0.1794, 0.3391]]), np.array([0.3383, 0.0461, 0.1095, -0.6037, -0.0096, -0.7492, -0.0385, 0.0725, 0.5482, -0.2127, -0.9608])\n";
    for (what, r) in [
        ("A @ v", "[0.34772254, -0.5181877699999999, -0.10364116000000001, 0.22166179000000003, 0.3512823, -0.44505332000000003, -0.80183808]"),
        ("A @ B", "[[-1.2475064200000001, 0.23980410000000005, 1.3226211700000001, -1.21990454, 0.14803249], [0.31157396, -0.55283868, 0.58594048, -0.12895528999999997, 0.19733409999999998], [-0.38456077, -0.20445401999999996, 1.05965313, -0.58924693, 0.28609602], [-0.7465981800000001, 0.20342064000000004, 0.5206493000000001, -0.71497403, -0.06817286], [-0.53056498, 0.3035133, 0.29901545, -0.31537446, 0.05649612999999999], [0.6457031599999999, -0.50846346, 0.32231947, 0.36223150000000004, 0.34125157], [1.2112067, -0.7048730400000001, -0.61685032, 0.71964642, -0.08832177999999997]]"),
        ("v @ B", "[-0.77358712, 0.56967324, 0.07941131999999995, -0.37632001000000004, -0.0747435]"),
        ("A.T @ A", "[[2.3184307800000004, -0.08116179000000001, -0.7529022299999999], [-0.08116179000000001, 1.8346490300000002, -0.1674992], [-0.7529022299999999, -0.1674992, 1.91072073]]"),
        ("v @ A.T", "[0.34772254, -0.5181877699999999, -0.10364116000000001, 0.22166179000000003, 0.3512823, -0.44505332000000003, -0.80183808]"),
        ("C @ w", "[-0.59125706, 1.4256025399999999, -1.54487322, 0.5132649799999998, -0.08663442999999998]"),
        ("C @ w[::-1]", "[0.09340233999999986, 0.5853320200000001, -1.1492300799999997, -1.2244666400000004, -1.10924096]"),
        ("C[:, ::2] @ w[:6]", "[-0.25150356999999995, 0.48809744, -0.1990314499999999, 0.42557662, 0.55499516]"),
        ("C.T @ C", "[[1.37995883, 0.8897248099999999, -0.34837643000000007, -0.32326269999999996, -1.0945238, 0.3811268, -1.5778484099999999, 0.70402556, -0.05218997000000014, -0.3713426100000001, 0.8386955300000001], [0.8897248099999999, 2.3920269800000002, -0.13480132, 0.27590134, -0.79701875, 0.6054059199999999, -1.2456882, 1.86054443, -1.2376391, 0.9297327300000001, 1.09423629], [-0.34837643000000007, -0.13480132, 1.2435126300000001, 0.05776122000000002, 1.1954676899999999, 0.58871585, 0.26077414000000004, -0.20643333000000005, 0.4280572800000001, 0.44560324, -0.04062551999999994], [-0.32326269999999996, 0.27590134, 0.05776122000000002, 1.4122209199999998, -0.40480988, 0.6500786399999999, 0.24297078, 0.7488778399999998, 0.16958718000000006, 0.69172142, 0.7906104199999999], [-1.0945238, -0.79701875, 1.1954676899999999, -0.40480988, 2.0044119300000003, -0.29203851, 1.2069740200000003, -0.77391575, 0.10886440000000003, 0.22528887, -1.12176542], [0.3811268, 0.6054059199999999, 0.58871585, 0.6500786399999999, -0.29203851, 1.2601221599999999, -0.61244365, 0.3423293199999999, 0.53487143, 0.6457153099999999, 1.12649525], [-1.5778484099999999, -1.2456882, 0.26077414000000004, 0.24297078, 1.2069740200000003, -0.61244365, 1.8519254500000002, -0.9808976700000002, 0.11587115000000006, 0.21725925000000001, -1.10749611], [0.70402556, 1.86054443, -0.20643333000000005, 0.7488778399999998, -0.77391575, 0.3423293199999999, -0.9808976700000002, 2.1197885100000002, -1.0479112500000003, 0.62280792, 0.95351824], [-0.05218997000000014, -1.2376391, 0.4280572800000001, 0.16958718000000006, 0.10886440000000003, 0.53487143, 0.11587115000000006, -1.0479112500000003, 1.37149537, -0.38428274999999995, 0.17851197000000002], [-0.3713426100000001, 0.9297327300000001, 0.44560324, 0.69172142, 0.22528887, 0.6457153099999999, 0.21725925000000001, 0.62280792, -0.38428274999999995, 1.10052219, 0.5074147], [0.8386955300000001, 1.09423629, -0.04062551999999994, 0.7906104199999999, -1.12176542, 1.12649525, -1.10749611, 0.95351824, 0.17851197000000002, 0.5074147, 1.4546812800000002]]"),
        ("C @ C.T", "[[3.42290828, -0.48770707, 0.0418960499999999, -0.20175916999999993, 0.2131673500000002], [-0.48770707, 2.4688473799999997, -2.3698671699999996, -1.14698663, -0.96946701], [0.0418960499999999, -2.3698671699999996, 4.35746779, 1.05455605, 1.84379526], [-0.20175916999999993, -1.14698663, 1.05455605, 4.15903007, 1.28182485], [0.2131673500000002, -0.96946701, 1.84379526, 1.28182485, 3.18241273]]"),
        ("w @ C.T", "[-0.59125706, 1.4256025399999999, -1.54487322, 0.5132649799999998, -0.08663442999999998]"),
        ("np.dot(w, w)", "2.33004851"),
        ("np.stack([A, A * 2]) @ v", "[[0.34772254, -0.5181877699999999, -0.10364116000000001, 0.22166179000000003, 0.3512823, -0.44505332000000003, -0.80183808], [0.69544508, -1.0363755399999999, -0.20728232000000002, 0.44332358000000005, 0.7025646, -0.8901066400000001, -1.60367616]]"),
        ("A.T @ np.arange(7)", "[4.124499999999999, -6.776400000000001, -1.6885000000000003]"),
        ("C @ np.ones((11, 6))", "[[2.2418, 2.2418, 2.2418, 2.2418, 2.2418, 2.2418], [-1.5714000000000001, -1.5714000000000001, -1.5714000000000001, -1.5714000000000001, -1.5714000000000001, -1.5714000000000001], [3.7567, 3.7567, 3.7567, 3.7567, 3.7567, 3.7567], [-2.4646999999999997, -2.4646999999999997, -2.4646999999999997, -2.4646999999999997, -2.4646999999999997, -2.4646999999999997], [1.6937000000000002, 1.6937000000000002, 1.6937000000000002, 1.6937000000000002, 1.6937, 1.6937]]"),
        ("C[:, 0] @ B[0]", "-0.13123981"),
        ("C.T[:, 0] @ w", "-0.59125706"),
        ("C.T[:, 0] @ C.T[:, 2]", "0.04189604999999985"),
        ("w[::-1] @ C[0]", "0.09340233999999986"),
        ("np.dot(w[::-1], C[0])", "0.09340233999999986"),
        ("np.dot(C[:, ::2], w[:6])", "[-0.25150356999999995, 0.48809744, -0.1990314499999999, 0.42557662000000007, 0.55499516]"),
        ("np.dot(C, w[::-1])", "[0.09340233999999989, 0.5853320199999998, -1.1492300799999997, -1.2244666400000002, -1.10924096]"),
        ("np.dot(C.T, B[0])", "[-0.13123980999999996, 1.33499065, -0.5390607400000001, -0.10167510000000002, -0.10925685999999998, -0.62522314, 0.08539185999999996, 1.0754559000000001, -1.56590474, 0.5395441099999999, -0.2465745]"),
    ] {
        assert_eq!(said(&format!("{given}r = ({what}).tolist()")), r, "{what}");
    }
}

#[test]
fn a_param_within_an_expression_has_the_name_it_goes_to() {
    let names = |source: &str| run(source).params.iter().map(|p| p.name.to_string()).collect::<Vec<_>>();
    assert_eq!(names("a = abs(param(-0.3, -1, 0))\nb, c = 2.7, param(18, 17, 19)\nd = [param(1, name='x'), param(2, name='y')]"), ["a", "c", "x", "y"]);
    assert!(wrong("a = param(1) + param(2)").to_string().contains("name="));
    assert!(wrong("print(param(1))").to_string().contains("name="));
    assert_eq!(said("def param(x):\n    return x * 2\nr = abs(param(3))"), "6");
}

