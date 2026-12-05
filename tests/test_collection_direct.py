"""Exercise the shared direct heads, public boundary and unconditional scores."""

import json
import subprocess
import sys
import unittest

import numpy as np
import torch

from src.forecasting.observation_features import acquisition
from src.forecasting.pilot.collection_evaluation import (
    groups,
    pair_counts,
    quality,
    rooted_key,
)
from src.forecasting.pilot.collection_training import CAPACITY, ROOT
from src.forecasting.pilot.data import _targets, graph_key
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.evaluation import compare
from src.forecasting.pilot.model import (
    DirectGraphPDE,
    GraphLogits,
    collection_context,
)
from src.forecasting.pilot.training import objective
from src.forecasting.structure import DecodedGraph, encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation


def peaked(values, classes):
    indices = torch.as_tensor(values).clamp_min(0)
    return (30.0 * torch.nn.functional.one_hot(indices, classes))[None, None]


class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.examples = {}
        cls.public = {}
        for _, path in groups(("train",)):
            rows = json.loads((path / "private.json").read_text())["truth"]
            for t in rows:
                key = json.dumps(t["graph"], sort_keys=True)
                if key in cls.examples:
                    continue
                public = path / "public.json"
                item = next(
                    o
                    for o in json.loads(public.read_text())["observations"]
                    if o["id"] == t["observation_id"]
                )
                obs = Observation.from_dict(item)
                c = acquisition(obs)
                cls.public.setdefault(c, str(public))
                cls.examples[key] = (
                    c,
                    encode_graph(
                        ExpressionDAG.from_dict(t["graph"]),
                        t["field_bindings"],
                        context=collection_context(obs),
                    ),
                )

    def test_all_targets_survive_compact_heads_and_both_fixed_schemas_use_roots(
        self,
    ):
        self.assertEqual(len(self.examples), 19)
        n = CAPACITY["slots"]
        for c, e in self.examples.values():
            t = _targets(e, n, CAPACITY["quantities"])
            self.assertTrue((t["bindings"][len(e.bindings) :] == -1).all())
            logits = GraphLogits(
                peaked(t["node_count"], n),
                peaked(t["equation_count"], 8),
                {
                    k: peaked(t[k], len(v))
                    for k, v in e.context.vocabularies.items()
                },
                peaked(t["operands"], n + 1),
                peaked(t["roots"], n),
                peaked(t["bindings"], n + 1),
            )
            p = logits.probabilities(0, 0, e.context)
            self.assertFalse(p.symbol_names)
            pred = decode_constrained(p)
            actual = encode_graph(
                pred.graph, pred.field_bindings, context=e.context
            )
            for k, v in _targets(actual, n, 4).items():
                np.testing.assert_array_equal(v, t[k])
            if c in ("ns", "maxwell"):
                p.roots[0] = p.roots[0, ::-1].copy()
                self.assertNotEqual(
                    graph_key(decode_constrained(p).graph),
                    graph_key(pred.graph),
                )
                # The first time derivative must follow its own order head.
                slot = next(
                    i
                    for i, node in enumerate(pred.graph.nodes)
                    if node.op == "differentiate"
                )
                p.nodes["size"][slot] = 0
                p.nodes["size"][slot, 1] = 1
                self.assertEqual(
                    decode_constrained(p).graph.nodes[slot].attrs["order"], 2
                )
                # Remove all source mass for its required operand.
                sources = p.gamma[:, slot, 0].copy()
                p.gamma[:, slot, 0] = 0
                with self.assertRaises(ValueError):
                    decode_constrained(p)
                p.gamma[:, slot, 0] = sources
                p.nodes["type"][0] = 0
                p.nodes["type"][
                    0, e.context.vocabularies["type"].index("subtract")
                ] = 1
                with self.assertRaises(ValueError):
                    decode_constrained(p)

    def test_mixed_grids_backpropagate_and_padding_has_no_binding_gradient(
        self,
    ):
        model = DirectGraphPDE(**CAPACITY)
        pooled = []
        for shape in ((8,), (4, 4), (3, 3, 3)):
            pooled.append(
                model.trajectory(
                    torch.randn(1, 54, *shape), torch.ones(1, *shape)
                )[0]
            )
        logits = model.readout(torch.cat(pooled))
        examples = [
            next(e for c, e in self.examples.values() if c == name)
            for name in ("rlc", "plate", "maxwell")
        ]
        rows = [_targets(e, CAPACITY["slots"], 4) for e in examples]
        targets = {
            k: torch.tensor(np.stack([r[k] for r in rows])).long()
            for k in rows[0]
        }
        logits.bindings.retain_grad()
        objective(logits, targets, []).backward()
        self.assertTrue((logits.bindings.grad[0, :, 2:] == 0).all())
        self.assertGreater(logits.bindings.grad[1, 0, 3].abs().sum(), 0)
        self.assertGreater(model.encoder[0].weight.grad.abs().sum(), 0)
        self.assertGreater(model.operand_query.weight.grad.abs().sum(), 0)

    def test_public_only_all_schemas_without_grammar_or_fit(self):
        self.assertEqual(len(self.public), 8)
        script = """
import json,sys
def audit(event,args):
    if event=='open' and str(args[0]).split('/')[-1].startswith('private') and str(args[0]).endswith('.json'):
        raise AssertionError(args[0])
sys.addaudithook(audit)
class Block:
    def find_spec(self,fullname,path=None,target=None):
        blocked=('src.physics','src.forecasting.scalar','src.forecasting.physical',
                 'src.forecasting.full.grammar','src.forecasting.full.fit','src.forecasting.full.forecast')
        if any(fullname==s or fullname.startswith(s+'.') for s in blocked):
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
import torch
from src.forecasting.pilot.model import forecast_observation,load_direct_checkpoint
from src.forecasting.pilot.decoding import decode_constrained
from src.observations import Observation
torch.set_num_threads(1)
model,norm=load_direct_checkpoint('.archive/results/collection_direct_v1/pde.pt')
valid=0
for path in sys.argv[1:]:
    with open(path) as f:
        item=json.load(f)['observations'][0]
    obs=Observation.from_dict(item)
    steps,_=forecast_observation(model,norm,obs)
    assert len(steps)==8 and len(steps[-1].bindings)==len(obs.blocks)
    try:
        decoded=decode_constrained(steps[-1])
    except ValueError:
        continue
    decoded.graph.validate()
    valid+=1
assert valid>0
"""
        subprocess.run(
            [sys.executable, "-c", script, *self.public.values()],
            cwd=ROOT,
            check=True,
        )

    def test_dead_branch_and_rejection_accounting(self):
        g = ExpressionDAG(("t",))
        u = g.symbol("u", depends_on=("t",))
        g.equation(g.operation("differentiate", u, axis="t", order=1), u)
        full, rooted = graph_key(g), rooted_key(g)
        g.symbol("unused", "parameter")
        self.assertNotEqual(full, graph_key(g))
        self.assertEqual(rooted, rooted_key(g))
        e = encode_graph(g, {"q": "u"})
        scores = quality(compare(DecodedGraph(g, {"q": "u"}), None, e.context))
        self.assertTrue(all(v == 0 for v in scores.values()))
        failed = dict(valid=False, key=None, exact=False)
        pairs = pair_counts(
            [(0, 1, "preserving"), (0, 1, "structural")], {0: failed, 1: failed}
        )
        self.assertEqual(pairs["preserving"]["equal"], 0)
        self.assertEqual(pairs["structural"]["changed"], 0)
        self.assertEqual(pairs["structural"]["assigned"], 1)
