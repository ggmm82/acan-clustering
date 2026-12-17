"""Verification of the single learning rule uniting tabular EM and generative concept networks."""
import importlib.util
import types
import unittest

import numpy as np

from acan.concept_algebra import centre_variance, natural_em_dict, natural_em_parameters, natural_em_step

TORCH = importlib.util.find_spec('torch') is not None
UI = importlib.util.find_spec('dash') is not None          # the page: not in the image of the worker


class UnifiedLearningAlgebraTest(unittest.TestCase):
    def test_step_one_equals_exact_tabular_batch_em_and_chunked_sums(self):
        rng = np.random.default_rng(11)
        n, k, d = 120, 4, 5
        x = rng.normal(size=(n, d))
        raw_t = rng.dirichlet(np.ones(k), size=n)
        batch_c = raw_t.sum(0)
        batch_u = raw_t.T @ x
        batch_q = raw_t.T @ (x * x)
        root = np.ones((1, d))
        kappa = 1.5

        log_c = rng.normal(size=k)
        g = rng.normal(size=(k, d))
        log_s = rng.normal(scale=.2, size=(k, d))

        new_log_c, new_g, new_log_s = natural_em_parameters(
            log_c, g, log_s, batch_c, batch_u, batch_q, root, kappa, step=1., xp=np
        )
        expected_g, expected_v = centre_variance(batch_c[:, None], batch_u, batch_q, root, kappa, np)
        expected_pi = batch_c / batch_c.sum()
        np.testing.assert_allclose(np.exp(new_log_c), expected_pi, atol=1e-12)
        np.testing.assert_allclose(new_g, expected_g, atol=1e-12)
        np.testing.assert_allclose(np.exp(2 * new_log_s), expected_v, atol=1e-12)

        # Streaming online EM with step = n_b / N_so_far equals the exact full-table additive statistics.
        running = None
        seen = 0
        for start in (0, 27, 73):
            stop = {0: 27, 27: 73, 73: n}[start]
            part_t, part_x = raw_t[start:stop], x[start:stop]
            part = dict(
                C=part_t.sum(0) / len(part_x),
                U=(part_t.T @ part_x) / len(part_x),
                Q=(part_t.T @ (part_x * part_x)) / len(part_x),
            )
            seen += len(part_x)
            running = natural_em_dict(running, part, step=len(part_x) / seen)
        np.testing.assert_allclose(running['C'] * n, batch_c, atol=1e-12)
        np.testing.assert_allclose(running['U'] * n, batch_u, atol=1e-12)
        np.testing.assert_allclose(running['Q'] * n, batch_q, atol=1e-12)

    @unittest.skipUnless(TORCH, 'torch required to verify autograd Fisher natural gradient identity')
    def test_infinitesimal_step_equals_complete_data_fisher_natural_gradient(self):
        import torch

        torch.manual_seed(7)
        n, k, d = 64, 3, 4
        z = torch.randn(n, d, dtype=torch.float64)
        log_c = torch.tensor([0.3, -0.4, 0.1], dtype=torch.float64, requires_grad=True)
        g = (torch.randn(k, d, dtype=torch.float64) * .6).detach().requires_grad_(True)
        log_s = (torch.randn(k, d, dtype=torch.float64) * .25).detach().requires_grad_(True)

        pi = torch.softmax(log_c, dim=-1)
        var = torch.exp(2 * log_s)
        log_det = 2 * log_s.sum(-1)
        quad = ((z[:, None, :] - g[None, :, :]) ** 2 / var[None, :, :]).sum(-1)
        log_comp = torch.log(pi)[None, :] - .5 * (quad + log_det[None, :] + d * np.log(2 * np.pi))
        ll = torch.logsumexp(log_comp, dim=-1).mean()
        ll.backward()

        with torch.no_grad():
            t = torch.softmax(log_comp, dim=-1)
            bc = t.sum(0)
            bu = t.T @ z
            bq = t.T @ (z * z)
            eps = 1e-7
            nlc, ng, nls = natural_em_parameters(
                log_c, g, log_s, bc, bu, bq, root=0., kappa=0., step=eps, xp=torch
            )
            em_vel_pi = (torch.exp(nlc) - pi) / eps
            em_vel_g = (ng - g) / eps
            em_vel_ls = (nls - log_s) / eps

            # Analytical inverse complete-data Fisher metric applied to Euclidean autograd gradients:
            fisher_vel_pi = log_c.grad                                 # dL / d(log c_k) = pi_hat_k - pi_k
            fisher_vel_g = (var / pi[:, None]) * g.grad                # F_g^{-1} = sigma_k^2 / pi_k
            fisher_vel_ls = (1. / (2. * pi[:, None])) * log_s.grad     # F_{log s}^{-1} = 1 / (2 pi_k)

            torch.testing.assert_close(em_vel_pi, fisher_vel_pi, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(em_vel_g, fisher_vel_g, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(em_vel_ls, fisher_vel_ls, atol=1e-6, rtol=1e-5)


@unittest.skipUnless(TORCH, 'torch required to test grouped readout and network growth dynamics')
class UnifiedNetworkMechanicsTest(unittest.TestCase):
    def test_grouped_token_log_prob_matches_dense_reference_values_and_gradients(self):
        import copy
        import torch
        from acan.lm.concept_net_training import Network, _GroupedTokenLogProb, _pad, frequency_groups

        torch.manual_seed(3)
        rng = np.random.default_rng(3)
        v = 120
        freq = 1. / (np.arange(1, v + 1) ** .9)
        groups = frequency_groups(freq)
        net = Network(dict(vocabulary=v, dim=16, layers=1, heads=2, concepts=4, window=2, grouped=True),
                      frequency=freq / freq.sum(), groups=groups)
        ref = copy.deepcopy(net)
        docs = [rng.choice(v, size=25, p=freq / freq.sum()) for _ in range(5)]
        ids, mask = _pad(docs)
        x_in, m_in, targets = ids[:, :-1], mask[:, :-1], ids[:, 1:]

        hf = net.states(x_in, m_in)
        flat_f, tgt_f = hf.reshape(-1, hf.shape[-1]), targets.reshape(-1)
        g_f = net.group[tgt_f]
        lp_gf = torch.log_softmax(net._logits(flat_f, net.group_centre, net.group_log_mass), -1).gather(1, g_f[:, None])[:, 0]
        in_f = _GroupedTokenLogProb.apply(flat_f, net._rank[tgt_f], g_f, net.centre.weight, net.log_mass,
                                          net.log_scale, net._members, net._valid)
        lp_fast = net._cache(hf, m_in, targets, (lp_gf + in_f).view(targets.shape))
        (-lp_fast.mean()).backward()

        h = ref.states(x_in, m_in)
        flat, tgt = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
        g = ref.group[tgt]
        lp_g = torch.log_softmax(ref._logits(flat, ref.group_centre, ref.group_log_mass), -1).gather(1, g[:, None])[:, 0]
        members, valid = ref._members[g], ref._valid[g]
        matching = torch.bmm(ref.centre.weight[members], flat.unsqueeze(-1)).squeeze(-1)
        norms = ref.centre.weight.square().sum(-1)[members]
        logits = (matching - .5 * norms) * torch.exp(-2 * ref.log_scale) + ref.log_mass[members]
        inside = torch.log_softmax(logits.masked_fill(~valid, float('-inf')), -1).gather(1, ref._rank[tgt][:, None])[:, 0]
        lp_ref = ref._cache(h, m_in, targets, (lp_g + inside).view(targets.shape))
        (-lp_ref.mean()).backward()

        torch.testing.assert_close(lp_fast, lp_ref, atol=1e-5, rtol=1e-5)
        for (name, p_fast), (_, p_ref) in zip(net.named_parameters(), ref.named_parameters()):
            if p_ref.grad is not None:
                torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-6, rtol=1e-5, msg=name)

    def test_added_third_layer_preserves_reading_yet_receives_nonzero_opening_signal(self):
        import torch
        from acan.lm.concept_net_training import Learner, Network

        torch.manual_seed(5)
        net = Network(dict(vocabulary=40, dim=16, layers=2, heads=2, concepts=3, window=2, grouped=True),
                      groups=np.arange(40) // 6)
        ids = np.tile(np.r_[np.arange(1, 15), 39], 4)
        Learner(net, tokens=32).learn(ids, eos=39)
        before = net.export().document(ids[:14])
        net.add_layer()
        np.testing.assert_allclose(net.export().document(ids[:14]), before, atol=1e-5)
        Learner(net, tokens=32).learn(ids, eos=39)
        self.assertNotAlmostEqual(float(net.layers[-1].gate.item()), 0., places=5)

    def test_corpus_bundles_preserve_exact_token_counts_and_mix_domains(self):
        from acan.lm.concept_trainer import corpus_bundles, piece_from_bundles

        eos = 99
        # Four distinct blocks of documents concatenated sequentially (domains 0, 1, 2, 3).
        stream = np.concatenate([
            np.tile(np.r_[np.full(30, d * 10 + 1, dtype=np.int64), eos], 20)
            for d in range(4)
        ])
        read = len(stream)
        bundles, offsets = corpus_bundles(stream, read, eos, seed=42, bundle_tokens=64)
        piece = 620
        steps = int(np.ceil(read / piece))
        pieces = [piece_from_bundles(stream, bundles, offsets, s * piece, min((s + 1) * piece, read))
                  for s in range(steps)]
        self.assertEqual(sum(len(p) for p in pieces), read)
        np.testing.assert_array_equal(
            np.bincount(np.concatenate(pieces), minlength=100),
            np.bincount(stream, minlength=100),
        )
        # First piece now samples multiple domains instead of only domain 0.
        distinct_domains = {int(v) // 10 for v in np.unique(pieces[0]) if v != eos}
        self.assertGreaterEqual(len(distinct_domains), 3)

    def test_generative_net_text_solves_tabular_xor_with_irrelevant_columns(self):
        import pandas as pd
        import torch
        from acan.lm.net_text import NetText

        def make_rows(n, seed):
            rng = np.random.default_rng(seed)
            w, p = rng.integers(0, 2, n), rng.integers(0, 2, n)
            return pd.DataFrame(dict(
                w=w, p=p,
                noise1=rng.integers(0, 8, n),
                noise2=rng.integers(0, 8, n),
                noise3=rng.integers(0, 8, n),
                play=(w == p).astype(int),
            ))

        train_df, val_df, test_df = make_rows(180, 1), make_rows(40, 2), make_rows(80, 3)
        # Disjoint token offsets per column: w(0..1), p(2..3), n1(4..11), n2(12..19), n3(20..27), play(28..29), eos=30
        offsets = [0, 2, 4, 12, 20, 28]
        eos, vocab = 30, 31

        def encode(df, include_target=True):
            arr = df.to_numpy(dtype=np.int64)
            cols = 6 if include_target else 5
            shifted = arr[:, :cols] + np.array(offsets[:cols], dtype=np.int64)
            if not include_target:
                return shifted
            with_eos = np.column_stack([shifted, np.full(len(df), eos, dtype=np.int64)])
            return with_eos.ravel()

        rng = np.random.default_rng(7)
        train_stream = np.concatenate([encode(train_df.iloc[rng.permutation(len(train_df))]) for _ in range(8)])
        val_stream = encode(val_df)
        weight = np.full(vocab, .05, dtype=np.float32)
        weight[28:30] = 5.
        weight[eos] = 0.

        torch.manual_seed(0)
        net_cfg = dict(dim=32, layers=2, heads=2, concepts=8, window=3, grouped=False, cache=0, passes=False)
        model = NetText(vocab, eos, budget=1 << 22, max_context=12, network=net_cfg, growth=False, weight=weight)
        model.decide_on = val_stream
        model.add(train_stream, train_stream, [val_stream], lambda: None)

        feats = encode(test_df, include_target=False)
        preds = [int(np.argmax(model.distribution(row)[28:30])) for row in feats]
        acc = float((np.array(preds) == test_df['play'].to_numpy()).mean())
        self.assertGreaterEqual(acc, .95)


class GradualTabularEMTest(unittest.TestCase):
    def test_gradual_online_em_rate_solves_tabular_xor_interaction(self):
        import pandas as pd
        from acan.core.concepts import ConceptModel

        class GradualModel(ConceptModel):
            def _em(self, s, data, weights, steps, rate=.5):
                return super()._em(s, data, weights, max(steps * 2, 8), rate=rate)

        def game(rows, seed):
            rng = np.random.default_rng(seed)
            w, p = rng.integers(0, 2, rows), rng.integers(0, 2, rows)
            return pd.DataFrame(dict(
                weather=np.where(w, 'rain', 'sun'),
                place=np.where(p, 'hall', 'field'),
                day=rng.integers(1, 29, rows),
                month=rng.integers(1, 13, rows),
                play=np.where(w == p, 'yes', 'no'),
            ))

        train, test = game(160, 10), game(80, 11)
        exact = ConceptModel(seed=0).fit(train, ['play'])
        gradual = GradualModel(seed=0).fit(train, ['play'])
        self.assertEqual(float((exact.predict(test, 'play') == test.play).mean()), 1.)
        self.assertEqual(float((gradual.predict(test, 'play') == test.play).mean()), 1.)

    @unittest.skipUnless(TORCH, 'PyTorch required')
    def test_growth_candidates_start_at_reference_nll_and_non_race_steps_stay_unanchored(self):
        import copy
        import torch
        from acan.lm.concept_net_training import Learner, Network, documents, held_out
        from acan.lm.net_text import NetText

        torch.manual_seed(2)
        rng = np.random.default_rng(2)
        eos = 40
        docs_raw = [np.r_[rng.integers(1, 20 if i % 2 == 0 else 40, size=18), eos] for i in range(60)]
        stream = np.concatenate(docs_raw)
        net = Network(dict(vocabulary=41, dim=16, layers=1, heads=1, concepts=1, window=2, grouped=False))
        Learner(net, tokens=64).learn(stream[:600], eos=eos)
        held = documents(stream[600:], eos, 64, begin=True)
        ref = float(-held_out(net, held).mean())
        split_net = copy.deepcopy(net); split_net.split_concepts(0)
        layer_net = copy.deepcopy(net); layer_net.add_layer()
        for name, cand in (('larghezza', net.widened()), ('teste', net.more_heads()),
                           ('strato', layer_net), ('concetti', split_net)):
            start_nll = float(-held_out(cand, held).mean())
            self.assertAlmostEqual(start_nll, ref, delta=0.015, msg=name)

        model = NetText(41, eos, 1 << 22, max_context=64, growth=True,
                        network=dict(dim=8, layers=1, heads=1, concepts=1, window=1, grouped=False, passes=False))
        model.add(stream[:300], stream, [stream[900:]], lambda: None)
        model.add(stream[300:600], stream, [stream[900:]], lambda: None)
        self.assertIsNotNone(model._learner)
        self.assertIsNone(model._learner.learner.anchor)
        self.assertFalse(model._learner.done)

    @unittest.skipUnless(TORCH, 'PyTorch required')
    def test_cooled_late_stage_network_still_grows_concepts_multiplicatively(self):
        """Even at the Robbins-Monro cooling floor (steps=50,000), doubling saturated concepts wins in NetText._race."""
        import torch
        from acan.lm.concept_net_training import documents
        from acan.lm.net_text import NetText

        torch.manual_seed(4)
        rng = np.random.default_rng(4)
        eos = 40
        # Each document mentions 1 value from each of 4 categories (5+4c..8+4c), followed by 4 filler tokens (beyond
        # window=1), then queries all 4 categories via cue_c (1+c) -> val_c: K=2 slots suffer 2-way category interference
        # within every document whereas K=4 allocates one dedicated slot per category.
        def make_slot_docs(count):
            out = []
            for _ in range(count):
                vals = [int(rng.integers(5 + 4 * c, 9 + 4 * c)) for c in range(4)]
                seq = [vals[int(c)] for c in rng.permutation(4)]
                seq.extend(rng.integers(21, 39, size=4).tolist())
                for q in rng.permutation(4):
                    seq.extend([1 + int(q), vals[int(q)]])
                seq.append(eos)
                out.append(np.array(seq, dtype=np.int64))
            return np.concatenate(out)

        warm_stream = make_slot_docs(800)
        race_stream = make_slot_docs(400)
        held_stream = make_slot_docs(300)
        model = NetText(41, eos, 1 << 22, max_context=32, growth=True,
                        network=dict(dim=16, layers=1, heads=1, concepts=2, window=1,
                                     cache=0, grouped=False, passes=False))
        model.next_race = 10 ** 9
        # Saturate K=2 first, then jump to the Robbins-Monro cooling floor (steps=50,000 -> cool=0.2).
        warm_docs = documents(warm_stream, eos, 32, begin=True)
        model.add(warm_stream, np.r_[warm_stream, race_stream], [held_stream], lambda: None)
        for _ in range(12):
            model._learner.learner.learn_documents(warm_docs)
        model.model.net = model._learner.learner.network.export()
        self.assertEqual(model.model.net.config['concepts'], [2])
        model._learner.learner.steps = 50_000
        self.assertAlmostEqual(model._learner.learner._step_lr(200), model._learner.learner.lr * .2, places=6)

        model.next_race = 0
        before_nll = float(-model.logp(held_stream, np.arange(1, len(held_stream))).mean())
        model.add(race_stream, np.r_[warm_stream, race_stream], [held_stream], lambda: None)
        after_nll = float(-model.logp(held_stream, np.arange(1, len(held_stream))).mean())
        self.assertEqual(model.races[0]['choice'], 'concetti')
        self.assertGreaterEqual(model.model.net.config['concepts'][0], 4)
        self.assertLess(after_nll, before_nll)

    def test_eos_less_stream_is_split_into_bounded_bundles(self):
        from acan.lm.concept_trainer import corpus_bundles, piece_from_bundles

        stream = np.arange(1, 40_001, dtype=np.int64) % 97
        bundles, offsets = corpus_bundles(stream, len(stream), eos=99, seed=7, bundle_tokens=1024)
        self.assertGreaterEqual(len(bundles), 9)
        self.assertTrue(all(b - a <= 4096 for a, b in bundles))
        rebuilt = piece_from_bundles(stream, bundles, offsets, 0, len(stream))
        self.assertEqual(len(rebuilt), len(stream))
        self.assertEqual(sorted(rebuilt.tolist()), sorted(stream.tolist()))

    @unittest.skipUnless(TORCH, 'PyTorch required')
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_parametric_ceilings_bounded_race_gap_and_resume_warm_start_continuity(self):
        from acan.lm.concept_lm import from_checkpoint_arrays
        from acan.lm.net_text import NetText

        rng = np.random.default_rng(12)
        eos = 30
        stream = np.concatenate([np.r_[rng.integers(1, 29, size=14), eos] for _ in range(80)])
        held = [stream[-300:]]

        # 1. Parametric ceilings filter candidate directions and skip races entirely once all ceilings are reached.
        capped = NetText(31, eos, 1 << 22, max_context=32, growth=True,
                         network=dict(dim=16, layers=2, heads=2, concepts=4, window=1, grouped=False, passes=False),
                         limits=dict(max_dim=16, max_layers=2, max_heads=2, max_concepts=8))
        capped.add(stream[:300], stream, held, lambda: None)
        self.assertTrue(capped.races)
        self.assertEqual({c['choice'] for c in capped.races[0]['candidates']}, {"com'è", 'concetti'})

        # Heads have no hidden ceiling: with only the width capped, doubling 8 heads stays a candidate.
        only_width = NetText(31, eos, 1 << 22, max_context=32, growth=True,
                             network=dict(dim=16, layers=2, heads=2, concepts=4, window=1, grouped=False, passes=False),
                             limits=dict(max_dim=16))
        eight_heads = types.SimpleNamespace(config=dict(dim=16, heads=8, concepts=[4, 4]), layers=[None, None])
        self.assertIn('teste', only_width._allowed_kinds(eight_heads)[0])
        # Growths switched off from the page do not race; the trainer reads the options of the queue at every piece.
        from acan.lm.concept_trainer import apply_growth_options
        apply_growth_options(only_width, dict(concept_network_growth=True, concept_growth_kinds=['concetti'], concept_max_dim=16))
        kinds, layer = only_width._allowed_kinds(types.SimpleNamespace(config=dict(dim=16, heads=8, concepts=[4, 4]), layers=[None, None]))
        self.assertEqual(kinds, ("com'è", 'concetti', 'concetti'))            # the concepts of each layer
        apply_growth_options(only_width, dict(concept_network_growth=True, concept_growth_kinds=['teste']))
        kinds, layer = only_width._allowed_kinds(types.SimpleNamespace(config=dict(dim=16, heads=8, concepts=[4, 4]), layers=[None, None]))
        self.assertEqual((kinds, layer), (("com'è", 'teste'), (None, None)))
        apply_growth_options(only_width, dict(concept_network_growth=False))
        self.assertFalse(only_width.growth)

        # The concepts of a layer race only when the layer uses enough of those it has (a share chosen on the page).
        from acan.lm.concept_net_training import Network as _Net
        gated = NetText(31, eos, 1 << 22, max_context=32, growth=True)
        two = _Net(dict(vocabulary=31, dim=16, layers=2, heads=2, concepts=[4, 8], window=1))
        def read(network, ids):                                              # a pass of learning, without a step
            x = torch.as_tensor(np.asarray(ids)[None, :-1]); network.train()
            with torch.no_grad():
                network.target_log_probs(x, torch.ones_like(x, dtype=torch.float32), torch.as_tensor(np.asarray(ids)[None, 1:]))
        import torch
        self.assertIsNone(gated._concept_usage(two))                            # nothing learned: nothing counted
        read(two, stream[:90])
        usage = gated._concept_usage(two)
        self.assertTrue(len(usage) == 2 and all(0 < u <= 1 for u in usage))
        gated.split_usage = 0                                                   # 0: every layer races, as before
        self.assertEqual([l for k, l in zip(*gated._allowed_kinds(two)) if k == 'concetti'], [0, 1])
        gated._concept_usage = lambda network: [.9, .2]                         # the first layer is full, the second is not
        gated.split_usage = 80
        self.assertEqual([l for k, l in zip(*gated._allowed_kinds(two)) if k == 'concetti'], [0])
        apply_growth_options(gated, dict(concept_split_usage=95))
        self.assertEqual([l for k, l in zip(*gated._allowed_kinds(two)) if k == 'concetti'], [])

        # One more layer races when the last layer works: its gate open at least a share of the mean of those before it.
        import torch
        deep = _Net(dict(vocabulary=31, dim=16, layers=3, heads=2, concepts=[4, 4, 4], window=1))
        with torch.no_grad():
            for layer, value in zip(deep.layers, (1.5, 1.3, .1)):          # the last layer nearly closed, as on the site
                layer.gate.fill_(value)
        gated.layer_usage = gated.split_usage = 0
        self.assertIn('strato', gated._allowed_kinds(deep)[0])              # 0: always, as before
        apply_growth_options(gated, dict(concept_layer_usage=50))
        self.assertNotIn('strato', gated._allowed_kinds(deep)[0])           # 0.1 is less than half of 1.4
        with torch.no_grad():
            deep.layers[-1].gate.fill_(1.)
        self.assertIn('strato', gated._allowed_kinds(deep)[0])              # open: the network may get deeper

        # Concepts in use: those holding at least a tenth of the share they would have if all were alike.
        import torch
        sparse = _Net(dict(vocabulary=31, dim=16, layers=1, heads=2, concepts=[8], window=1))
        with torch.no_grad():
            sparse.layers[0].log_c[:, 4:] = -30.                         # four concepts of every head hold nothing
        read(sparse, stream[:400])
        self.assertEqual(NetText._concept_usage(gated, sparse), [.5])    # (the instance one is replaced above)

        # The width it starts from, chosen apart from the ceiling: it starts there and can still widen.
        narrow = NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_dim=64), start_dim=16)
        self.assertEqual(narrow.network['dim'], 16)
        self.assertIn('larghezza', narrow._allowed_kinds(types.SimpleNamespace(
            config=dict(dim=16, heads=4, concepts=[16, 64]), layers=[None, None]))[0])
        self.assertEqual(NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_dim=64)).network['dim'], 32)
        small = NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_dim=64),
                        start=dict(dim=16, layers=3, heads=2, concepts=8))     # every starting size chosen
        self.assertEqual({k: small.network[k] for k in ('dim', 'layers', 'heads', 'concepts')},
                         dict(dim=16, layers=3, heads=2, concepts=[8, 8, 8]))
        capped = NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_concepts=16), start=dict(concepts=8))
        self.assertEqual(NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_concepts=4),
                                 start=dict(layers=2)).network['concepts'], [4, 4])               # the ceiling still holds
        pyramid = NetText(4096, eos, 1 << 22, growth=True, start=dict(layers=3, concepts=16)).network['concepts']
        self.assertEqual(pyramid, [16, 16, 16])                                  # all alike: no pyramid forced
        self.assertEqual(NetText(4096, eos, 1 << 22, growth=True, start=dict(layers=3, concepts=1024)).network['concepts'],
                         [1024, 1024, 1024])                                     # no hidden ceiling: 0 means none
        self.assertEqual(NetText(4096, eos, 1 << 22, growth=True, limits=dict(max_concepts=1024),
                                 start=dict(layers=3, concepts=1024)).network['concepts'], [1024, 1024, 1024])
        from acan.lm.queue_options import validate_options
        from acan.vis.long_training import profile
        queue = dict(profile(False), architecture='concepts', name='coda', passes=1., save_steps=10, concept_start_dim=16,
                     concept_start_heads=4, concept_max_dim=64, concept_max_heads=0)
        self.assertEqual(validate_options(queue, legacy=True)['concept_start_dim'], 16)
        for bad in (-8, 128, 30):                                 # negative, above the ceiling, not divisible by the 4 heads
            with self.assertRaisesRegex(ValueError, 'arghezza iniziale'):
                validate_options(dict(queue, concept_start_dim=bad), legacy=True)
        self.assertEqual(validate_options(dict(queue, concept_start_dim=12, concept_max_concepts=0, concept_max_dim=0,
                                               concept_max_layers=500, concept_max_heads=0), legacy=True)['concept_max_layers'], 500)
        self.assertEqual(validate_options(dict(queue, concept_start_layers=3, concept_start_heads=2,
                                               concept_start_concepts=8), legacy=True)['concept_start_heads'], 2)
        for bad in (dict(concept_split_usage=101), dict(concept_split_usage=-1), dict(concept_layer_usage=150),
                    dict(concept_start_heads=3), dict(concept_start_layers=-1), dict(concept_start_concepts=1),
                    dict(concept_start_heads=8, concept_max_heads=4)):
            with self.assertRaises(ValueError):
                validate_options(dict(queue, **bad), legacy=True)
        deep = types.SimpleNamespace(config=dict(dim=16, heads=2, concepts=[1024] * 6), layers=[None] * 6)
        kinds, layer = only_width._allowed_kinds(deep)                # nor on layers (6) or concepts (1024)
        self.assertIn('strato', kinds)
        self.assertIn('concetti', kinds)

        saturated = NetText(31, eos, 1 << 22, max_context=32, growth=True,
                            network=dict(dim=16, layers=2, heads=2, concepts=4, window=1, grouped=False, passes=False),
                            limits=dict(max_dim=16, max_layers=2, max_heads=2, max_concepts=4))
        saturated.add(stream[:300], stream, held, lambda: None)
        self.assertEqual(saturated.races, [])

        # 2. Checkpoint save/restore preserves steps, lr, and never overflows int64 even at astronomical race_gap;
        #    prepare_warm_start cleanly resets queue-relative counters while preserving learned token/step cooling.
        saturated._learner.learner.steps = 12_345
        saturated._learner.learner.lr = 1.5e-3
        saturated.next_race = 10 ** 22
        saturated.race_gap = 10 ** 22
        restored = from_checkpoint_arrays(saturated.arrays())
        self.assertEqual(restored._saved_steps, 12_345)
        self.assertAlmostEqual(restored._saved_lr, 1.5e-3, places=6)
        self.assertLessEqual(restored.race_gap, 1 << 60)                # no ceiling on the gap, but int64 safe

        restored.prepare_warm_start(growth=True, limits=dict(max_dim=32, max_layers=3, max_heads=4, max_concepts=16))
        self.assertEqual((restored.read, restored.next_race, restored.race_gap), (0, 0, 0))
        self.assertEqual(restored.limits['max_dim'], 32)
        restored.add(stream[300:600], stream[300:900], held, lambda: None)
        self.assertGreaterEqual(restored._learner.learner.steps, 12_345)
        # a step halved by an older version (1.5e-3 saved) is not inherited, nor the half step of a wider network won in
        # a race: the schedule of the steps decides it
        self.assertEqual(restored._learner.learner.lr, 3e-3)

    @unittest.skipUnless(TORCH, 'PyTorch required')
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_hierarchical_abstraction_subconcept_graph_and_pure_concept_share(self):
        import copy
        import torch
        from acan.lm.concept_net import ConceptNet
        from acan.lm.concept_net_training import Learner, Network, lexical_concepts
        from acan.lm.net_text import NetText
        from acan.vis.long_training import network_graph_figure, network_graph_info

        torch.manual_seed(7)
        # 1. The multi-view network: concepts, local view, no K^2 matrices between concepts
        pyr = Network(dict(vocabulary=64, dim=32, layers=3, heads=4, concepts=[16, 64, 128],
                           window=1, view_window=16, grouped=True),
                      groups=np.arange(64) // 8)
        self.assertEqual(pyr.config['cache'], 16)
        self.assertIsNotNone(pyr.layers[0].key)
        self.assertEqual(tuple(pyr.layers[0].pos_bias.shape), (4, 16))
        self.assertFalse(any(name.endswith(('.A', '.parent')) for name, _ in pyr.named_parameters()))
        fp = pyr.footprint()
        self.assertEqual(fp, pyr.export().footprint())

        # 2. Torch, NumPy bulk, NetCursor (observe + prefill), restore, and all growth morphisms agree
        #    with every concept in the memory (K <= 32) and with the memory in families (K = 64: 32 families).
        routed = Network(dict(vocabulary=32, dim=16, layers=2, heads=2, concepts=[16, 64],
                              window=2, view_window=8, grouped=True),
                         groups=np.arange(32) // 6)
        with torch.no_grad():
            for p in routed.parameters():
                p.add_(torch.randn_like(p) * .12)
        ids = np.random.default_rng(9).integers(0, 31, size=24)
        x = torch.as_tensor(ids[None, :-1])
        with torch.no_grad():
            expected = routed.target_log_probs(x, torch.ones_like(x, dtype=torch.float32), torch.as_tensor(ids[None, 1:]))[0].numpy()
        exported = routed.export()
        np.testing.assert_allclose(np.log(exported.targets(ids)), expected, atol=2e-4)
        whole = exported.document(ids)
        cursor = exported.cursor()
        self.assertEqual(cursor.mass[1].shape, (2, 32))  # the memory keeps 32 families even when K_2 = 64
        cursor.prefill(ids[:11])
        for tok in ids[11:-1]:
            cursor.observe(tok)
        np.testing.assert_allclose(cursor.distribution(), whole[-1], atol=1e-5)

        widened_zero = routed.widened(noise=0)
        np.testing.assert_allclose(widened_zero.export().document(ids), whole, atol=1e-5)
        heads_zero = routed.more_heads(noise=0)
        np.testing.assert_allclose(heads_zero.export().document(ids), whole, atol=1e-5)
        restored = Network.restore(ConceptNet.from_arrays(exported.arrays()))
        np.testing.assert_allclose(restored.export().document(ids), whole, atol=1e-5)
        # Gradient and online Fisher-EM on a layer whose memory is in families run cleanly:
        self.assertTrue(np.isfinite(Learner(routed, lr=2e-3, tokens=64).learn(np.r_[ids, 31, ids, 31], eos=31, warmup=2)))

        # A network of an older architecture (a K^2 matrix A between concepts) is refused, not read as another:
        older = exported.arrays()
        older[next(k for k in older if k.endswith('layers.0.g')).replace('.g', '.A')] = np.zeros((2, 16, 16), np.float32)
        with self.assertRaises(ValueError):
            Network.restore(ConceptNet.from_arrays(older))

        # Adding a tabular sub-concept layer starts closed (t=0 exact) and opens cleanly by gradient (no dead gate=0).
        torch.manual_seed(0)                                   # its own start, not what the checks above left
        layered = Network(dict(vocabulary=24, dim=16, layers=1, heads=2, concepts=4, window=2, view_window=8))
        qa_stream = []
        rng = np.random.default_rng(11)
        for _ in range(120):
            topic = int(rng.integers(4, 12))
            filler = rng.integers(12, 20, size=4).tolist()
            # Question token `topic` before filler determines the answer token `topic` after turn marker 2:
            qa_stream.extend([1, topic, *filler, 2, topic, 23])
        qa_arr = np.asarray(qa_stream, np.int64)
        Learner(layered, lr=4e-3, tokens=64).learn(qa_arr, eos=23, warmup=5)
        layered.add_layer()
        self.assertAlmostEqual(float(layered.layers[1].gate.item()), 0., places=6)
        Learner(layered, lr=4e-3, tokens=64).learn(qa_arr, eos=23, warmup=5)
        self.assertGreater(abs(float(layered.layers[1].gate.item())), .05)
        qa_net = layered.export()
        # Verify Q&A grounding: asking topic=7 vs topic=9 shifts probability decisively onto the asked answer token!
        p7 = qa_net.cursor(); p7.prefill([23, 1, 7, 13, 14, 15, 16, 2]); d7 = p7.distribution()
        p9 = qa_net.cursor(); p9.prefill([23, 1, 9, 13, 14, 15, 16, 2]); d9 = p9.distribution()
        self.assertGreater(d7[7], d7[9] * 3.)
        self.assertGreater(d9[9], d9[7] * 3.)

        # 3. On real language vocabularies the network starts small (one layer, one head, 32 concepts) and grows by races.
        lang_growing = NetText(4096, 0, 1 << 22, growth=True)
        self.assertEqual((lang_growing.network['layers'], lang_growing.network['heads'], lang_growing.network['concepts']),
                         (1, 1, [32]))
        growing = NetText(32, 31, 1 << 22, growth=True,
                          limits=dict(max_dim=64, max_layers=0, max_heads=0, max_concepts=0))
        start_net = Network(dict(growing.network, vocabulary=32))
        kinds0, _ = growing._allowed_kinds(start_net)
        self.assertIn('strato', kinds0)     # one more layer races from the start: it does not wait for the concepts
        mid_net = Network(dict(growing.network, vocabulary=32, layers=2, concepts=[4, 4]))
        kinds_mid, split = growing._allowed_kinds(mid_net)
        self.assertIn('strato', kinds_mid)
        self.assertEqual([layer for kind, layer in zip(kinds_mid, split) if kind == 'concetti'], [0, 1])   # every layer races

        # 4. Semantic lexical concepts cluster words by distributional context, and graph exposes multi-parent links.
        fam_a = np.column_stack([np.full(300, 1), rng.integers(4, 10, 300), np.full(300, 2), np.full(300, 20)]).ravel()
        fam_b = np.column_stack([np.full(300, 3), rng.integers(10, 16, 300), np.full(300, 0), np.full(300, 20)]).ravel()
        coords, lex_groups = lexical_concepts(np.r_[fam_a, fam_b], vocabulary=24, dim=16, eos=20)
        self.assertIsNotNone(coords)
        self.assertEqual(len(set(lex_groups[4:10]) & set(lex_groups[10:16])), 0)

        g_data = pyr.export().graph([np.arange(1, 30), np.arange(5, 35)])
        self.assertTrue({n['role'] for n in g_data['nodes']} <= {f'concetto dello strato {i}' for i in (1, 2, 3)})   # no generality assumed
        self.assertIsNotNone(network_graph_figure(g_data, head=1))
        if g_data['nodes']:
            self.assertIsNotNone(network_graph_info(g_data, g_data['nodes'][0]['id']))


if __name__ == '__main__':
    unittest.main()
