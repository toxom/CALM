<!--
  PhaseDiagramView.svelte

  NOTE: written without sight of app/src/lib/api/client.ts, so this calls
  fetch() directly against the FastAPI base URL rather than going through
  whatever helper client.ts exports. Swap the fetch call for your existing
  client wrapper once wired in — the shape of the request/response is fixed
  by backend/api/experiments/models.py either way.

  Parameters: cohesion / cross_cohesion are shared-ones fractions in [0,1]
  between fixed-weight sparse patterns, not raw Hamming distances — this
  matches the validated fixed-weight address model. Defaults below are the
  ACTUAL parameters from a completed, validated sweep
  (phase_diagram_001_cluster_sweep_*.csv) — not a guess: w=31=round(1024*
  0.03), r=[53..68] is the real measured transition band at that weight.
-->
<script lang="ts">
  import { onMount } from 'svelte';
  import PhaseDiagramHeatmap from '../visualization/PhaseDiagramHeatmap.svelte';
  import { slide } from 'svelte/transition';
  import { savedSweepsVisible } from '$lib/stores/ui';

  const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

  let vectorDim = $state(1024);
  let wData = $state(31); // round(1024 * 0.03) — matches the validated sweep
  let wAddr = $state(31); // round(1024 * 0.03) — matches the validated sweep
  let cohesionValues = $state('0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0');
  let crossCohesionValues = $state('0.0, 0.02, 0.05, 0.1, 0.2, 0.4');
  let rValues = $state('53, 54, 56, 58, 60, 62, 64, 66, 68');
  let samplesPerPoint = $state(20000);
  let stableThresh = $state(0.05);
  let contamThresh = $state(0.3);
  let seed = $state(0);

  let loading = $state(false);
  let error: string | null = $state(null);
  let points: any[] = $state([]);
  let sourceLabel: string | null = $state(null);

  // File listing/selection state
  type FileInfo = { filename: string; modified: string; size_bytes: number };
  let availableFiles: FileInfo[] = $state([]);
  let selectedFile: string | null = $state(null);
  let listDirectory: string | null = $state(null);
  let listDirectoryExists: boolean | null = $state(null);
  let listChecked = $state(false);

  function parseFloatList(s: string): number[] {
    return s.split(',').map((x) => parseFloat(x.trim())).filter((x) => !Number.isNaN(x));
  }

  function parseIntList(s: string): number[] {
    return s.split(',').map((x) => parseInt(x.trim(), 10)).filter((x) => !Number.isNaN(x));
  }

  async function refreshFileList() {
    error = null;
    try {
      const res = await fetch(`${API_BASE}/experiments/phase-diagram/list`);
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail ?? `Request failed (${res.status})`);
      }
      const data = await res.json();
      listChecked = true;
      listDirectory = data.directory;
      listDirectoryExists = data.exists;
      availableFiles = data.files;
      if (availableFiles.length > 0 && !selectedFile) {
        selectedFile = availableFiles[0].filename; // most recent, per API's sort order
      }
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  }

  onMount(() => {
    refreshFileList();
  });

  async function runSweep() {
    loading = true;
    error = null;
    try {
      const res = await fetch(`${API_BASE}/experiments/phase-diagram/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          vector_dim: vectorDim,
          w_data: wData,
          w_addr: wAddr,
          cohesion_values: parseFloatList(cohesionValues),
          cross_cohesion_values: parseFloatList(crossCohesionValues),
          r_values: parseIntList(rValues),
          samples_per_point: samplesPerPoint,
          stable_thresh: stableThresh,
          contam_thresh: contamThresh,
          seed
        })
      });

      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail ?? `Request failed (${res.status})`);
      }

      const data = await res.json();
      points = data.points;
      sourceLabel = `Live sweep · ${data.num_points} points`;
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      loading = false;
    }
  }

  async function loadSelectedResults() {
    if (!selectedFile) {
      error = 'No file selected.';
      return;
    }
    loading = true;
    error = null;
    try {
      const res = await fetch(
        `${API_BASE}/experiments/phase-diagram/results/${encodeURIComponent(selectedFile)}`
      );

      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail ?? `Request failed (${res.status})`);
      }

      const data = await res.json();
      points = data.points;
      sourceLabel = `${data.message} · ${data.num_points} points`;
      // Reflect the loaded run's actual r range in the heatmap's slider,
      // even if it differs from the form's current r_values input.
      const loadedR = [...new Set(points.map((p: any) => p.r))].sort((a: number, b: number) => a - b);
      if (loadedR.length > 0) rValues = loadedR.join(', ');
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      loading = false;
    }
  }

  function formatSize(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
</script>

<div class="flex flex-col gap-6 p-6">
  <!-- <h2 class="text-xl text-white font-semibold">Phase Diagram Sweep</h2> -->
  <p class="text-sm text-gray-500">
    Sweeps (cohesion, cross-cohesion, radius) and classifies each point as
    stable / blending / contamination, per Section 6 of R3. Cohesion is the
    fraction of a pattern's ones shared with its cluster center.
  </p>


  <!-- Live sweep parameters -->
  <div class="grid grid-cols-2 gap-4 max-w-8xl">
    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Vector dim (n)
      <input type="number" bind:value={vectorDim} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Seed
      <input type="number" bind:value={seed} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>

    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Data weight (w_data)
      <input type="number" bind:value={wData} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Address weight (w_addr)
      <input type="number" bind:value={wAddr} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>

    <label class="flex flex-col gap-1 text-sm col-span-2 text-gray-400">
      cohesion values (intra-cluster shared-ones fraction, 0-1, comma-separated)
      <input type="text" bind:value={cohesionValues} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <label class="flex flex-col gap-1 text-sm col-span-2 text-gray-400">
      cross-cohesion values (cross-cluster shared-ones fraction, 0-1, comma-separated)
      <input type="text" bind:value={crossCohesionValues} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <label class="flex flex-col gap-1 text-sm col-span-2 text-gray-400">
      r values (comma-separated)
      <input type="text" bind:value={rValues} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>

    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Samples / point
      <input type="number" bind:value={samplesPerPoint} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <div></div>

    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Stable threshold
      <input type="number" step="0.01" bind:value={stableThresh} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
    <label class="flex text-gray-400 flex-col gap-1 text-sm">
      Contamination threshold
      <input type="number" step="0.01" bind:value={contamThresh} class="border rounded px-2 py-1 border-gray-700 bg-gray-800" />
    </label>
  </div>

  <button
    onclick={runSweep}
    disabled={loading}
    class="w-fit px-4 py-2 rounded bg-teal-600 w-full max-w-[400px] text-white text-sm disabled:opacity-50"
  >
    {loading ? 'Running…' : 'Run sweep (live)'}
  </button>

  {#if error}
    <p class="text-sm text-red-600">{error}</p>
  {/if}

  {#if sourceLabel}
    <p class="text-xs text-gray-400">{sourceLabel}</p>
  {/if}

  {#if points.length > 0}
    <PhaseDiagramHeatmap {points} rValues={parseIntList(rValues)} />
  {/if}
    <!-- Saved results: list + select -->
{#if $savedSweepsVisible}
  <div
    class="fixed md:bottom-[60px] bottom-[100px] left-0 md:left-16 right-0 z-10 px-0 md:px-6 "
    transition:slide={{ duration: 200 }}
  >
      <div class="max-w-7xl mx-auto min-w-0 max-h-[40vh] bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 rounded-t-2xl border-t border-gray-600 overflow-y-auto flex flex-col gap-2 rounded p-4 bg-gray-800/95 backdrop-blur shadow-lg">

      <div class="flex items-center justify-between">
        <h3 class="text-sm font-semibold text-gray-300">Saved sweep results</h3>
        <button onclick={refreshFileList} class="btn-refresh">
        	<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
		<polyline points="23 4 23 10 17 10" />
		<polyline points="1 20 1 14 7 14" />
		<path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
	</svg>
          Refresh
        </button>
      </div>

      {#if listChecked && listDirectory}
        <p class="text-xs text-gray-500 font-mono break-all">
          {listDirectory} {listDirectoryExists ? '' : '(does not exist)'}
        </p>
      {/if}

      {#if listChecked && availableFiles.length === 0}
        <p class="text-xs text-amber-600">
          No sweep CSVs found in that directory. Run <code>python SDMPreMark.py 6</code>
          from <code>backend/utils/</code>, then click "Refresh list".
        </p>
      {:else if availableFiles.length > 0}
        <div class="flex items-center gap-2 flex-wrap">
      <select
        bind:value={selectedFile}
        class="border border-gray-700 bg-gray-900 text-gray-400 rounded-lg px-2 py-1 text-xs flex-1 min-w-0 w-full sm:w-auto max-w-full truncate"
      >
        {#each availableFiles as f}
          <option value={f.filename} title={f.filename}>
            {f.filename} — {formatSize(f.size_bytes)} — {new Date(f.modified).toLocaleString()}
          </option>
        {/each}
      </select>
          <button
            onclick={loadSelectedResults}
            disabled={loading || !selectedFile}
            class="px-3 py-1 rounded-lg border border-gray-700 bg-gray-900 text-gray-200 text-sm disabled:opacity-50 whitespace-nowrap"
          >
            {loading ? 'Loading…' : 'Load selected'}
          </button>
        </div>
      {/if}
    </div>
    </div>
  {/if}
</div>
