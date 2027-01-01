<script lang="ts">
	import { onMount } from 'svelte';

	const API_BASE = import.meta.env.PUBLIC_API_BASE || 'http://localhost:8000';

	interface Point {
		pattern_id: string;
		text: string;
		mode: string;
		x: number;
		y: number;
		cluster: number; // -1 = not in any cluster
		timestamp: number;
	}

	let points = $state<Point[]>([]);
	let loading = $state(false);
	let error = $state('');
	let hoveredId = $state<string | null>(null);
	let explainedVariance = $state<number[]>([]);
	let stress = $state<number | null>(null);
	let method = $state<'mds' | 'pca'>('mds');
	let threshold = $state(0.7);
	let simOrder = $state<string[]>([]);
	let similarity = $state<number[][]>([]);
	let nClusters = $state(0);

	// One colour per cluster; patterns outside any cluster are grey.
	const CLUSTER_COLORS = [
		'#7F77DD', '#1D9E75', '#D85A30', '#D4537E', '#378ADD',
		'#639922', '#BA7517', '#E24B4A', '#17A2B8', '#B36AE2'
	];
	const NO_CLUSTER = '#888780';
	const colorFor = (c: number) => (c < 0 ? NO_CLUSTER : CLUSTER_COLORS[c % CLUSTER_COLORS.length]);

	async function loadEmbeddings() {
		loading = true;
		error = '';
		try {
			const res = await fetch(
				`${API_BASE}/llm/patterns/embeddings?method=${method}&threshold=${threshold}`
			);
			const data = await res.json();
			if (data.points && data.points.length > 0) {
				points = data.points;
				explainedVariance = data.explained_variance || [];
				stress = data.stress ?? null;
				simOrder = data.similarity_order || [];
				similarity = data.similarity || [];
				nClusters = data.n_clusters ?? 0;
			} else {
				points = [];
				error = data.message || 'No data';
			}
		} catch {
			error = 'Failed to load embeddings';
		} finally {
			loading = false;
		}
	}

	function setMethod(m: 'mds' | 'pca') {
		method = m;
		loadEmbeddings();
	}

	function getCanvasCoords(pts: Point[], width = 560, height = 360, padding = 48) {
		if (pts.length === 0) return [];
		const xs = pts.map((p) => p.x);
		const ys = pts.map((p) => p.y);
		const minX = Math.min(...xs), maxX = Math.max(...xs);
		const minY = Math.min(...ys), maxY = Math.max(...ys);
		const rangeX = maxX - minX || 1;
		const rangeY = maxY - minY || 1;
		return pts.map((p) => ({
			...p,
			cx: padding + ((p.x - minX) / rangeX) * (width - padding * 2),
			cy: padding + ((p.y - minY) / rangeY) * (height - padding * 2),
			color: colorFor(p.cluster)
		}));
	}

	// Legend grouped by cluster, largest first.
	function groups(pts: ReturnType<typeof getCanvasCoords>) {
		const byCluster = new Map<number, typeof pts>();
		for (const p of pts) {
			if (!byCluster.has(p.cluster)) byCluster.set(p.cluster, []);
			byCluster.get(p.cluster)!.push(p);
		}
		return [...byCluster.entries()].sort((a, b) => (a[0] < 0 ? 1 : b[0] < 0 ? -1 : a[0] - b[0]));
	}

	// Similarity matrix cell colour: 0 = dark, 1 = bright teal.
	function cellColor(v: number) {
		const t = Math.max(0, Math.min(1, v));
		const a = 0.08 + 0.92 * t;
		return `rgba(29, 158, 117, ${a.toFixed(3)})`;
	}

	const textOf = (id: string) => points.find((p) => p.pattern_id === id)?.text ?? id;
	const clusterOf = (id: string) => points.find((p) => p.pattern_id === id)?.cluster ?? -1;

	onMount(loadEmbeddings);
</script>

<h2 class="sr-only">Similarity cluster visualization of stored patterns</h2>

<div style="padding: 1rem 0;">
	<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem; gap: 12px; flex-wrap: wrap;">
		<div style="font-size: 13px; color: var(--color-text-secondary);">
			{#if points.length > 0}
				{#if method === 'pca' && explainedVariance.length === 2}
					PCA variance: PC1 {(explainedVariance[0] * 100).toFixed(1)}% · PC2 {(explainedVariance[1] * 100).toFixed(1)}%
				{:else if stress !== null}
					MDS on cosine distance · stress {stress.toFixed(2)}
				{/if}
				· {nClusters} cluster{nClusters === 1 ? '' : 's'}
			{/if}
		</div>
		<div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
			<div style="display: flex; border: 1px solid #475569; border-radius: 8px; overflow: hidden; font-size: 12px;">
				<button onclick={() => setMethod('mds')} style="padding: 4px 10px; background: {method === 'mds' ? '#0f766e' : 'transparent'}; color: inherit; border: none; cursor: pointer;">MDS</button>
				<button onclick={() => setMethod('pca')} style="padding: 4px 10px; background: {method === 'pca' ? '#0f766e' : 'transparent'}; color: inherit; border: none; cursor: pointer;">PCA</button>
			</div>
			<label style="font-size: 12px; color: var(--color-text-secondary); display: flex; align-items: center; gap: 6px;">
				cluster cut (min avg. similarity {(1 - threshold).toFixed(2)})
				<input type="range" min="0.5" max="0.95" step="0.05" bind:value={threshold} onchange={loadEmbeddings} />
			</label>
			<button onclick={loadEmbeddings} class="btn-refresh">
				<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
					<polyline points="23 4 23 10 17 10" />
					<polyline points="1 20 1 14 7 14" />
					<path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
				</svg>
				Refresh
			</button>
		</div>
	</div>

	{#if loading}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary); font-size: 14px;">Loading clusters…</div>
	{:else if error}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary); font-size: 14px;">{error}</div>
	{:else if points.length === 0}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary); font-size: 14px;">No patterns stored yet</div>
	{:else}
		{@const mapped = getCanvasCoords(points)}
		<div style="position: relative; border: 1px solid #475569; border-radius: 12px; overflow: hidden; background: #1e293b;">
			<svg viewBox="0 0 560 360" width="100%" style="display: block;">
				{#each [0.25, 0.5, 0.75] as t}
					<line x1={560 * t} y1="0" x2={560 * t} y2="360" stroke="rgba(255,255,255,0.15)" stroke-width="1" />
					<line x1="0" y1={360 * t} x2="560" y2={360 * t} stroke="rgba(255,255,255,0.15)" stroke-width="1" />
				{/each}
				{#each mapped as p (p.pattern_id)}
					<g
						role="button"
						tabindex="0"
						aria-label={p.text}
						onmouseenter={() => (hoveredId = p.pattern_id)}
						onmouseleave={() => (hoveredId = null)}
						style="cursor: pointer;"
					>
						<circle
							cx={p.cx}
							cy={p.cy}
							r={hoveredId === p.pattern_id ? 10 : 7}
							fill={p.color}
							opacity={hoveredId && hoveredId !== p.pattern_id ? 0.3 : 0.9}
							style="transition: r 0.15s, opacity 0.15s;"
						/>
						{#if hoveredId === p.pattern_id}
							<rect x={p.cx + 14} y={p.cy - 18} width={Math.min(p.text.length * 7 + 16, 230)} height={24} rx="4" fill="var(--color-background-primary)" stroke="var(--color-border-secondary)" stroke-width="0.5" />
							<text x={p.cx + 22} y={p.cy - 2} font-size="12" fill="var(--color-text-primary)" style="pointer-events: none;">
								{p.text.length > 30 ? p.text.slice(0, 30) + '…' : p.text}
							</text>
						{/if}
					</g>
				{/each}
				<text x="8" y="354" font-size="11" fill="var(--color-text-tertiary)">{method === 'pca' ? 'PC2 ↑' : 'dim 2 ↑'}</text>
				<text x="500" y="354" font-size="11" fill="var(--color-text-tertiary)">{method === 'pca' ? 'PC1 →' : 'dim 1 →'}</text>
			</svg>
		</div>

		<!-- legend grouped by cluster -->
		<div style="margin-top: 12px; display: flex; flex-direction: column; gap: 8px;">
			{#each groups(mapped) as [c, members]}
				<div>
					<div style="font-size: 12px; color: var(--color-text-secondary); margin-bottom: 4px;">
						{c < 0 ? 'Not in a cluster' : `Cluster ${c + 1}`} · {members.length}
					</div>
					<div style="display: flex; flex-wrap: wrap; gap: 8px;">
						{#each members as p (p.pattern_id)}
							<div
								style="display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--color-text-secondary); opacity: {hoveredId && hoveredId !== p.pattern_id ? 0.4 : 1}; transition: opacity 0.15s;"
								onmouseenter={() => (hoveredId = p.pattern_id)}
								onmouseleave={() => (hoveredId = null)}
								role="presentation"
							>
								<span style="width: 8px; height: 8px; border-radius: 50%; background: {p.color}; flex-shrink: 0;"></span>
								{p.text.length > 40 ? p.text.slice(0, 40) + '…' : p.text}
							</div>
						{/each}
					</div>
				</div>
			{/each}
		</div>

		<!-- pairwise cosine similarity, ordered by cluster -->
		{#if similarity.length > 1}
			{@const n = similarity.length}
			{@const cell = Math.max(10, Math.min(22, Math.floor(520 / n)))}
			<div style="margin-top: 20px;">
				<div style="font-size: 13px; color: var(--color-text-secondary); margin-bottom: 6px;">
					Pairwise cosine similarity (ordered by cluster; brighter = more similar)
				</div>
				<div style="border: 1px solid #475569; border-radius: 12px; background: #1e293b; padding: 10px; overflow: auto;">
					<svg width={cell * n + 2} height={cell * n + 2} style="display: block;">
						{#each similarity as row, i}
							{#each row as v, j}
								<rect
									x={j * cell + 1}
									y={i * cell + 1}
									width={cell - 1}
									height={cell - 1}
									fill={cellColor(v)}
									stroke={hoveredId && (simOrder[i] === hoveredId || simOrder[j] === hoveredId) ? '#fff' : 'none'}
									stroke-width="0.6"
									role="presentation"
									onmouseenter={() => (hoveredId = simOrder[i])}
									onmouseleave={() => (hoveredId = null)}
								>
									<title>{textOf(simOrder[i]).slice(0, 50)} ↔ {textOf(simOrder[j]).slice(0, 50)}: {v.toFixed(2)}</title>
								</rect>
							{/each}
						{/each}
					</svg>
					<div style="display: flex; gap: 3px; margin-top: 6px;">
						{#each simOrder as id}
							<span style="width: {cell - 1}px; height: 4px; background: {colorFor(clusterOf(id))};"></span>
						{/each}
					</div>
				</div>
			</div>
		{/if}
	{/if}
</div>
