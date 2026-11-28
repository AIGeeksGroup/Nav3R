"""Instrument a SHA-pinned proposer without changing its original return values."""
import ast
import hashlib
import types
import numpy as np

PIN = '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'


def bbox(points):
    lo = points.min(0); hi = points.max(0)
    center = (lo + hi) / 2
    size = np.maximum(hi - lo, .2)
    assert np.all(points >= center - size / 2 - 1e-5)
    assert np.all(points <= center + size / 2 + 1e-5)
    return dict(center_habitat=center.tolist(), size_habitat=size.tolist(),
                min_habitat=lo.tolist(), max_habitat=hi.tolist())


def instrument(shadow, module):
    from pathlib import Path
    source = Path(module.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == PIN
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PointProposer')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'propose')
    # No original expression is replaced. One CPU-only export follows each original meta append.
    method.body.insert(0, ast.parse('self._bbox_export = []').body[0])
    additions = 0
    for node in ast.walk(method):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'idx':
            assert isinstance(node.body[-1], ast.Expr)
            assert ast.unparse(node.body[-1]).startswith('meta.append(')
            node.body.append(ast.parse('self._bbox_export.append(_export_bbox(pts))').body[0])
            additions += 1
    assert additions == 1
    method.name = '_instrumented_propose'
    unit = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(module.__dict__, _export_bbox=bbox)
    exec(compile(unit, '<sha-pinned-aabb-export>', 'exec'), namespace)
    shadow.propose = types.MethodType(namespace['_instrumented_propose'], shadow)


def tests():
    p = np.array([[0.,0.,0.], [0.,0.,0.], [3.,2.,1.]], np.float32)
    b = bbox(p)
    assert b['center_habitat'] == [1.5, 1., .5]
    assert not np.array_equal(p.mean(0), b['center_habitat'])
    z = bbox(np.zeros((30,3), np.float32))
    assert np.allclose(z['size_habitat'], [.2,.2,.2])
    return dict(midpoint=True, cluster_containment=True, minimum_extent=True)


if __name__ == '__main__': print(tests())
