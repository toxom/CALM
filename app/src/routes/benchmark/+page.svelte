<script lang="ts">
	// backend/utils/SDMPreMark.py modes 1-5 and 7 (comprehensive, focused,
	// critical, compare, validate, multiscale) are CLI-only right now —
	// there's no FastAPI route for them yet, only for phase_diagram (mode 6),
	// via backend/api/.../routes.py. This page runs phase_diagram for real;
	// the other modes are shown as a "not yet wired" panel rather than faked.

	import CapacitySweep from '../../lib/components/analysis/CapacityCliff.svelte';
	import { slide } from 'svelte/transition';
	import { capacityVisible } from '$lib/stores/ui';
	// Adjust if this app mounts the router under a different prefix.
const API_BASE = 'http://localhost:8000/experiments';
	type Regime = 'stable' | 'blending' | 'contamination' | 'insufficient_data';

	type PhaseSweepPoint = {
		cohesion: number;
		cross_cohesion: number;
		r: number;
		intra_overlap: number;
		cross_overlap: number;
		regime: Regime;
	};

	type PhaseSweepResponse = {
		success: boolean;
		vector_dim: number;
		w_data: number;
		w_addr: number;
		num_points: number;
		points: PhaseSweepPoint[];
		message?: string;
	};

	type CapacityRow = {
		vector_dim: number;
		num_locations: number;
		item_count: number;
		cohesion: number;
		r: number;
		num_clusters: number;
		cross_cohesion: number;
		n_trials: number;
		mean_active_recall: number;
		min_active_recall: number;
		mean_active_precision: number;
		frac_recall_failure: number;
		mean_confidence: number;
		mean_match_ratio: number;
	};

	type FileInfo = { filename: string; modified: string; size_bytes: number };

		let capacityFileList = $state<FileInfo[]>([]);
	let capacityFileListError = $state<string | null>(null);
	let capacityRows = $state<CapacityRow[]>([]);
	let capacityLoadError = $state<string | null>(null);
	let loadingCapacityFile = $state<string | null>(null);
 

	// --- form state --------------------------------------------------------

	let vectorDim = $state(1024);
	let wData = $state<number | null>(null);
	let wAddr = $state<number | null>(null);
	let cohesionValuesInput = $state('0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0');
	let crossCohesionValuesInput = $state('0.0, 0.02, 0.05, 0.1, 0.2, 0.4');
	let rValuesInput = $state('20, 40, 53, 58, 62, 68, 80, 100, 120');
	let samplesPerPoint = $state(20000);
	let stableThresh = $state(0.05);
	let contamThresh = $state(0.3);
	let seed = $state(0);

	// --- run state -----------------------------------------------------

	let running = $state(false);
	let runError = $state<string | null>(null);
	let result = $state<PhaseSweepResponse | null>(null);

	// --- previous runs ---------------------------------------------------

	let fileList = $state<FileInfo[]>([]);
	let fileListError = $state<string | null>(null);
	let loadingFile = $state<string | null>(null);

		const uniqueSorted = (vals: number[]) => Array.from(new Set(vals)).sort((a, b) => a - b);
const availableR = $derived(uniqueSorted(capacityRows.map((r) => r.r)));
const availableClusters = $derived(uniqueSorted(capacityRows.map((r) => r.num_clusters)));
 
let selectedR = $state<number | null>(null);
let selectedClusters = $state<number | null>(null);
 
// CapacitySweep (CapacityCliff.svelte) expects: series: {label, points:{x,y}[]}[]
const capacityChartSeries = $derived.by(() => {
	if (selectedR === null || selectedClusters === null) return [];
	const filtered = capacityRows.filter((r) => r.r === selectedR && r.num_clusters === selectedClusters);
	const cohesionValues = uniqueSorted(filtered.map((r) => r.cohesion));
	return cohesionValues.map((c) => ({
		label: `cohesion=${c}`,
		points: filtered
			.filter((r) => r.cohesion === c)
			.map((r) => ({ x: r.item_count, y: r.mean_active_recall }))
			.sort((a, b) => a.x - b.x)
	}));
});
 
async function refreshCapacityFileList() {
	capacityFileListError = null;
	try {
		const res = await fetch(`${API_BASE}/benchmark/list?test_type=capacity`);
		if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
		const data = await res.json();
		capacityFileList = data.files ?? [];
	} catch (err) {
		capacityFileListError = err instanceof Error ? err.message : 'Failed to load capacity run history.';
	}
}
 
async function loadCapacityFile(filename: string) {
	loadingCapacityFile = filename;
	capacityLoadError = null;
	try {
		const res = await fetch(
			`${API_BASE}/benchmark/results?test_type=capacity&filename=${encodeURIComponent(filename)}`
		);
		if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
		const data = await res.json();
		capacityRows = data.rows as CapacityRow[];
		const rs = uniqueSorted(capacityRows.map((r) => r.r));
		const cs = uniqueSorted(capacityRows.map((r) => r.num_clusters));
		selectedR = rs.length ? rs[0] : null;
		selectedClusters = cs.length ? cs[0] : null;
	} catch (err) {
		capacityLoadError = err instanceof Error ? err.message : 'Failed to load capacity results.';
	} finally {
		loadingCapacityFile = null;
	}
}
 
// === Add this line right next to your existing refreshFileList() init call at the bottom of <script> ===
// refreshCapacityFileList();

	function parseNumberList(input: string): number[] {
		return input
			.split(',')
			.map((s) => s.trim())
			.filter((s) => s.length > 0)
			.map((s) => Number(s))
			.filter((n) => !Number.isNaN(n));
	}

	const regimeOrder: Regime[] = ['stable', 'blending', 'contamination', 'insufficient_data'];

	const regimeStyle: Record<Regime, string> = {
		stable: 'bg-emerald-50 text-emerald-700 border-emerald-200',
		blending: 'bg-amber-50 text-amber-700 border-amber-200',
		contamination: 'bg-red-50 text-red-700 border-red-200',
		insufficient_data: 'bg-gray-100 text-gray-500 border-gray-200'
	};

	function regimeCounts(points: PhaseSweepPoint[]): Record<Regime, number> {
		const counts: Record<Regime, number> = {
			stable: 0,
			blending: 0,
			contamination: 0,
			insufficient_data: 0
		};
		for (const p of points) counts[p.regime]++;
		return counts;
	}

	async function refreshFileList() {
		fileListError = null;
		try {
			const res = await fetch(`${API_BASE}/phase-diagram/list`);
			if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
			const data = await res.json();
			fileList = data.files ?? [];
		} catch (err) {
			fileListError = err instanceof Error ? err.message : 'Failed to load run history.';
		}
	}

	async function runSweep() {
		running = true;
		runError = null;
		result = null;

		const cohesion_values = parseNumberList(cohesionValuesInput);
		const cross_cohesion_values = parseNumberList(crossCohesionValuesInput);
		const r_values = parseNumberList(rValuesInput).map((n) => Math.round(n));

		if (cohesion_values.length === 0 || cross_cohesion_values.length === 0 || r_values.length === 0) {
			runError = 'Cohesion, cross-cohesion, and r values each need at least one number.';
			running = false;
			return;
		}

		try {
			const res = await fetch(`${API_BASE}/phase-diagram/run`, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					vector_dim: vectorDim,
					w_data: wData,
					w_addr: wAddr,
					cohesion_values,
					cross_cohesion_values,
					r_values,
					samples_per_point: samplesPerPoint,
					stable_thresh: stableThresh,
					contam_thresh: contamThresh,
					seed
				})
			});
			if (!res.ok) {
				const body = await res.json().catch(() => null);
				throw new Error(body?.detail ?? `${res.status} ${res.statusText}`);
			}
			result = await res.json();
			await refreshFileList();
		} catch (err) {
			runError = err instanceof Error ? err.message : 'Sweep failed.';
		} finally {
			running = false;
		}
	}

	async function loadFile(filename: string) {
		loadingFile = filename;
		runError = null;
		try {
			const res = await fetch(`${API_BASE}/phase-diagram/results/${encodeURIComponent(filename)}`);
			if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
			result = await res.json();
		} catch (err) {
			runError = err instanceof Error ? err.message : 'Failed to load result file.';
		} finally {
			loadingFile = null;
		}
	}

	refreshFileList();
	refreshCapacityFileList(); 
	const unwiredModes = [
		{ id: '1', name: 'comprehensive', desc: 'Full parameter sweep (long runtime)' },
		{ id: '2', name: 'focused', desc: 'Reinforcement effect analysis' },
		{ id: '3', name: 'critical', desc: 'Critical radius mapping' },
		{ id: '4', name: 'compare', desc: 'Dense vs sparse comparison' },
		{ id: '5', name: 'validate', desc: 'Confirm sparse encoding is working' },
		{ id: '7', name: 'multiscale', desc: 'Phase diagram sweep across multiple (n, w) scales' }
	];
</script>

<div class="p-6 mx-auto space-y-8">
	<header>
		<!-- <h1 class="text-2xl font-semibold text-teal-700">Benchmark</h1> -->
		<p class="text-gray-500 mt-1">Configure and run SDM benchmark sweeps.</p>
	</header>


	<section class="bg-gray-800 border border-gray-900 rounded-lg p-6 space-y-6 mt-4">
		<h2 class="text-lg font-semibold text-gray-100">Phase diagram sweep</h2>

		<div class="grid grid-cols-2 md:grid-cols-3 gap-4">
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Vector dim (n)
				<input type="number" bind:value={vectorDim} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				w_data (blank = 3% of n)
				<input
					type="number"
					value={wData ?? ''}
					oninput={(e) => (wData = e.currentTarget.value === '' ? null : Number(e.currentTarget.value))}
					class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900"
				/>
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				w_addr (blank = 3% of n)
				<input
					type="number"
					value={wAddr ?? ''}
					oninput={(e) => (wAddr = e.currentTarget.value === '' ? null : Number(e.currentTarget.value))}
					class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900"
				/>
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Samples per point
				<input type="number" bind:value={samplesPerPoint} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Stable threshold
				<input type="number" step="0.01" bind:value={stableThresh} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Contamination threshold
				<input type="number" step="0.01" bind:value={contamThresh} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Seed
				<input type="number" bind:value={seed} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900" />
			</label>
		</div>

		<div class="space-y-3">
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Cohesion values (comma-separated, 0–1)
				<input type="text" bind:value={cohesionValuesInput} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900 font-mono text-sm" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				Cross-cohesion values (comma-separated, 0–1)
				<input type="text" bind:value={crossCohesionValuesInput} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900 font-mono text-sm" />
			</label>
			<label class="flex flex-col gap-1 text-sm text-gray-600">
				r values (comma-separated integers)
				<input type="text" bind:value={rValuesInput} class="border border-gray-600 bg-gray-700 rounded px-3 py-2 text-gray-900 font-mono text-sm" />
				<span class="text-xs text-gray-400">
					address_distance_mean_std isn't exposed over the API yet, so r values are entered
					manually here — pick a range around the known transition band for your n/w, or run
					the sweep with a wide guess first and narrow it once you see where regimes shift.
				</span>
			</label>
		</div>

		<div class="flex items-center gap-3">
			<button
				onclick={runSweep}
				disabled={running}
				class="bg-teal-600 hover:bg-teal-700 disabled:bg-gray-300 text-white font-medium px-4 py-2 rounded transition"
			>
				{running ? 'Running sweep…' : 'Run sweep'}
			</button>
			{#if runError}
				<span class="text-red-600 text-sm">{runError}</span>
			{/if}
		</div>
	</section>

	{#if result}
		<section class="bg-white border border-gray-200 rounded-lg p-6 space-y-4">
			<div class="flex items-center justify-between">
				<h2 class="text-lg font-semibold text-gray-900">Results</h2>
				<span class="text-sm text-gray-500">
					n={result.vector_dim}, w_data={result.w_data}, w_addr={result.w_addr}, {result.num_points} points
				</span>
			</div>

			<div class="flex gap-3 flex-wrap">
				{#each regimeOrder as regime}
					<div class="border rounded px-4 py-2 {regimeStyle[regime]}">
						<div class="text-xs uppercase tracking-wide opacity-70">{regime}</div>
						<div class="text-xl font-semibold">{regimeCounts(result.points)[regime]}</div>
					</div>
				{/each}
			</div>

			<div class="overflow-x-auto max-h-96 overflow-y-auto border border-gray-100 rounded">
				<table class="w-full text-sm">
					<thead class="bg-gray-50 sticky top-0">
						<tr class="text-left text-gray-500">
							<th class="px-3 py-2">Cohesion</th>
							<th class="px-3 py-2">Cross-cohesion</th>
							<th class="px-3 py-2">r</th>
							<th class="px-3 py-2">Intra overlap</th>
							<th class="px-3 py-2">Cross overlap</th>
							<th class="px-3 py-2">Regime</th>
						</tr>
					</thead>
					<tbody>
						{#each result.points as p}
							<tr class="border-t border-gray-100 text-gray-700">
								<td class="px-3 py-1.5">{p.cohesion}</td>
								<td class="px-3 py-1.5">{p.cross_cohesion}</td>
								<td class="px-3 py-1.5">{p.r}</td>
								<td class="px-3 py-1.5">{p.intra_overlap.toFixed(4)}</td>
								<td class="px-3 py-1.5">{p.cross_overlap.toFixed(4)}</td>
								<td class="px-3 py-1.5">
									<span class="px-2 py-0.5 rounded border text-xs {regimeStyle[p.regime]}">{p.regime}</span>
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</section>
	{/if}

	<section class="bg-gray-800 border border-gray-600 rounded-lg p-6 space-y-3">
		<h2 class="text-lg font-semibold text-gray-200">Previous runs</h2>
		{#if fileListError}
			<p class="text-red-600 text-sm">{fileListError}</p>
		{:else if fileList.length === 0}
			<p class="text-gray-400 text-sm">No saved sweep results yet.</p>
		{:else}
			<ul class="divide-y divide-gray-100">
				{#each fileList as f (f.filename)}
					<li class="flex items-center justify-between py-2">
						<div>
							<div class="text-sm text-gray-800 font-mono">{f.filename}</div>
							<div class="text-xs text-gray-400">
								{new Date(f.modified).toLocaleString()} · {(f.size_bytes / 1024).toFixed(1)} KB
							</div>
						</div>
						<button
							onclick={() => loadFile(f.filename)}
							disabled={loadingFile === f.filename}
							class="text-teal-700 hover:text-teal-900 text-sm font-medium disabled:text-gray-300"
						>
							{loadingFile === f.filename ? 'Loading…' : 'Load'}
						</button>
					</li>
				{/each}
			</ul>
		{/if}
	</section>

	<section class="bg-gray-700 border border-gray-600 rounded-lg p-6 space-y-3">
		<h2 class="text-lg font-semibold text-gray-300">Other benchmark modes</h2>
		<p class="text-md text-gray-200">
			These modes exist in <code class="font-mono text-xs bg-gray-900 py-1 px-2 rounded">SDMPreMark.py</code>
			but aren't wired to an API route yet — run them from the command line for now:
			<code class="font-mono text-xs bg-gray-900 py-1 px-2 rounded">python SDMPreMark.py &lt;mode&gt;</code>.
		</p>
		<ul class="grid grid-cols-1 md:grid-cols-2 gap-2 text-sm">
			{#each unwiredModes as m}
				<li class="flex items-center gap-2 text-gray-500">
					<span class="font-mono text-xs bg-gray-200 text-gray-700 px-1.5 py-0.5 rounded">{m.id}</span>
					<span class="font-medium">{m.name}</span>
					<span class="text-gray-400">— {m.desc}</span>
				</li>
			{/each}
		</ul>
	</section>

{#if $capacityVisible}
	<div
		class="fixed md:bottom-[60px] bottom-[100px] left-0 md:left-16 right-0 z-10 px-0 md:px-6 "
		transition:slide={{ duration: 200 }}
	>
		<section class="max-w-7xl mx-auto max-h-[50vh] overflow-y-auto bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 rounded-t-2xl border-t border-gray-600 backdrop-blur  p-0 space-y-4">
			<h2 class=" px-4 pt-2 text-sm font-semibold text-gray-100">Capacity results</h2>

 		<section class="max-w-7xl mx-auto max-h-[50vh] overflow-y-auto  p-0 space-y-4">

	{#if capacityFileListError}
		<p class="text-red-400 text-sm">{capacityFileListError}</p>
	{:else if capacityFileList.length === 0}
		<p class="text-gray-400 text-sm">
			No capacity CSVs found yet. Run <code class="font-mono text-xs bg-gray-900 px-1 rounded">python capacity_experiment.py</code> first.
		</p>
	{:else}
		<div class="flex items-center gap-3 justify-center pb-2">
			<select
				class="border inline-flex max-w-[340px] border-gray-600 bg-gray-700 rounded-lg px-3 py-2 text-sm text-gray-100"
				onchange={(e) => loadCapacityFile(e.currentTarget.value)}
			>
				<option value="" disabled selected>Select a run…</option>
				{#each capacityFileList as f (f.filename)}
					<option value={f.filename}>{f.filename}</option>
				{/each}
			</select>
			{#if loadingCapacityFile}
				<span class="text-sm text-gray-400">Loading…</span>
			{/if}
		</div>
	{/if}
 
	{#if capacityLoadError}
		<p class="text-red-400 text-sm">{capacityLoadError}</p>
	{/if}
 
	{#if capacityRows.length > 0}
		<div class="flex items-center gap-4">
			<label class="flex items-center gap-2 text-sm text-gray-300">
				r:
				<select bind:value={selectedR} class="border border-gray-600 bg-gray-700 rounded px-2 py-1 text-gray-100">
					{#each availableR as r}
						<option value={r}>{r}</option>
					{/each}
				</select>
			</label>
			<label class="flex items-center gap-2 text-sm text-gray-300">
				num_clusters:
				<select bind:value={selectedClusters} class="border border-gray-600 bg-gray-700 rounded px-2 py-1 text-gray-100">
					{#each availableClusters as c}
						<option value={c}>{c}</option>
					{/each}
				</select>
			</label>
		</div>
 
		{#if capacityChartSeries.length > 0}
			<div class="bg-white rounded p-4">
				<CapacitySweep
					series={capacityChartSeries}
					xLabel="item count"
					yLabel="mean active-bit recall"
					logX={true}
					yDomain={[0, 1]}
				/>
			</div>
		{:else}
			<p class="text-gray-400 text-sm">No data for this r / num_clusters combination.</p>
		{/if}
	{/if}
	</section>
	</div>
{/if}
</div>