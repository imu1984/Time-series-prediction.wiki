<h2 dir="ltr">Verdict</h2>
<p dir="ltr">The core instinct is right, and better than most attempts at this. Encoding layout as the <strong>rank of <code>past_values</code></strong> and carrying topology as a <strong>typed sidecar validated at the batch boundary</strong> is the correct load-bearing decision. <code>TimeSeriesBatch</code> stays one vocabulary, <code>adapt_batch</code> stays the escape hatch, and non-spatial models are untouched. That's the hard part and you got it.</p>
<p dir="ltr">But I would not merge this yet. Not because of bugs — because <strong>you're about to freeze a contract on a sample size of one model</strong>, and I can already show you where it breaks.</p>
<hr>
<h2 dir="ltr">The thing that matters more than everything else</h2>
<p dir="ltr"><code>SpatialLayout</code> collapses two genuinely independent axes into one enum:</p>
<ul dir="ltr">
<li><strong>Arrangement</strong> — how values are laid out in the tensor: none / set / grid. A <em>shape</em> concern.</li>
<li><strong>Topology</strong> — what relational input the model consumes: dense shared adjacency / batched adjacency / sparse <code>edge_index</code> / learned / coordinates only / none. A <em>relational</em> concern.</li>
</ul>
<p dir="ltr">Map your target models onto both axes:</p>
<div dir="ltr">
Model | Arrangement | Topology
-- | -- | --
STGCN, DCRNN | set | dense shared
Graph WaveNet, AGCRN | set | learned (no input graph)
GATv2, Graph Transformer | set | sparse edge_index
PatchTST-style channel independence | set | none
ConvLSTM, Earthformer | grid | implicit neighborhood

</div>
<p dir="ltr">Two smaller ones: <code>SpatialBatchTransform.__init__</code> rejects <code>"raise"</code> with the message <em>"must be 'raise', 'per_node', or 'flatten'"</em>; and the new mask check uses static <code>value.shape != reference.shape</code> while every neighboring check uses <code>tf.debugging.assert_equal(tf.shape(...))</code> — inconsistent, and it can false-positive when one tensor has a known batch dim and the other doesn't.</p>
<hr>
<h2 dir="ltr">Smaller notes</h2>
<ul dir="ltr">
<li><strong><code>ChebConv</code> is misnamed.</strong> ChebNet's Chebyshev recursion runs on the rescaled Laplacian <code>2L/λ_max − I</code>; this runs it on the adjacency. It's correct-ish <em>given</em> a symmetric-normalized adjacency (spectrum in <code>[-1,1]</code>), which is what the docstring asks for — but the contract is enforced only by comment, and an unnormalized adjacency diverges silently. Either assert, or normalize internally, or name it <code>AdjacencyPolynomialConv</code>. For a library selling SOTA fidelity, the name shouldn't imply a different operator.</li>
<li><strong><code>laplacian()</code> breaks composability.</strong> Every other transform in <code>transforms.py</code> is <code>GraphStructure → GraphStructure</code>; this one returns a bare ndarray, so <code>symmetric_normalize(laplacian(g))</code> fails. The docstring notes it, which is a sign it should return a structure (or live elsewhere).</li>
<li><strong>Keras layers constructed inside <code>call</code>.</strong> <code>FoldSpatialToBatch()</code> in <code>_temporal</code> and <code>UnfoldBatchToSpatial(...)</code> in <code>_restore</code> are instantiated per forward pass. They're weight-free so nothing leaks, but it's per-call object churn and layer-tracking noise for what are pure reshapes. Make them functions, or build them once in <code>__init__</code>.</li>
<li><strong><code>normalize_batch</code> mutates <code>self</code>.</strong> <code>self._batch_build_shapes = {...}</code> inside the forward path is exactly what your <code>.ai/review-rules.md</code> flags, and it calls <code>as_tensor_dict()</code> every step just to record shapes. It also records the <em>last</em> batch seen, so the saved build config carries whatever batch size inference happened to use. Record on first build, with <code>None</code> for the batch dim.</li>
<li><strong><code>padding="same"</code> in the temporal conv</strong> deviates from STGCN's valid padding. No target leakage (the receptive field stays inside the observed lookback), but it changes the operator versus the paper — worth a docstring line.</li>
<li><strong>Typo in permanent history.</strong> PR title and commit message both say "spatical". Fix before merge; it's going into git log and the changelog.</li>
<li><strong>Checklist is entirely unchecked</strong>, and it shows: no <code>CHANGELOG.md</code> entry, no <code>docs/</code> update (<code>architecture.rst</code> documents the batch contract you just extended and is now stale), no example, no benchmark registration. Your <code>.ai/AGENTS.md</code> requires the changelog for large changes, and <code>review-rules.md</code> says new models must be registered in <code>benchmark/registry.py</code>.</li>
<li><strong>No graph dataset means STGCN is unvalidated.</strong> Every test on it is a shape assertion. Patch coverage is 73%, and the uncovered lines are concentrated in exactly the new abstraction (<code>builders.py</code> 54%, <code>structure.py</code> 77%, <code>fold_layer.py</code> 70%). For a library whose pitch is SOTA models, "the tensor is the right shape" isn't validation — one METR-LA or PEMS-BAY loader plus a reference MAE would be.</li>
</ul>
<hr>
<h2 dir="ltr">How I'd sequence this</h2>
<p dir="ltr">Your stated goal is temporal + spatial + spatio-temporal + graph under one clean abstraction. The risk isn't that this PR is wrong — it's that it's <em>nearly</em> right and will get built on before the seams are tested.</p>
<ol dir="ltr">
<li><strong>Split arrangement from topology</strong> (the #1 item). Cheap now, expensive after three models depend on <code>accepted_layouts</code>.</li>
<li><strong>Move capability checks back to construction time</strong>, per your own architecture doc. Fold <code>spatial_strategy</code> into a <code>SpatialAdapter</code> object.</li>
<li><strong>Give the structure ownership of its field semantics</strong> — kills the string sniffing and the 5.8 GB broadcast together.</li>
<li><strong>Fix the four blocking bugs</strong>, and fix the STGCN capability declaration.</li>
<li><strong>Drop <code>GridStructure</code></strong> from this PR. Ship it with ConvLSTM when rank-5 has a real consumer.</li>
<li><strong>Then add the second graph model — Graph WaveNet, using the <code>AdaptiveAdjacency</code> you already wrote.</strong> This is the important one. A one-model abstraction is a guess. The second model, deliberately chosen to stress a <em>different</em> topology axis (learned instead of given), is what tells you whether the contract holds. If step 1 is done, Graph WaveNet should slot in with no contract changes. If it needs contract changes, better to discover that now, at two models, than at six.</li>
<li><strong>Then one graph dataset + one reference number</strong>, so "supports STGCN" means something a user can check.</li></ol>