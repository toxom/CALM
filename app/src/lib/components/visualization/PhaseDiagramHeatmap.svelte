<!--
  PhaseDiagramHeatmap.svelte

  Renders a 2D slice (cohesion x cross_cohesion) of the 3D sweep grid,
  colored by regime, with an r-slider to page through the third axis. Plain
  SVG, no charting library — swap for whatever PatternHeatmap.svelte already
  uses if you'd rather stay consistent with that component's approach.
-->
<script lang="ts">
  type Point = {
    cohesion: number;
    cross_cohesion: number;
    r: number;
    intra_overlap: number;
    cross_overlap: number;
    regime: 'stable' | 'blending' | 'contamination' | 'insufficient_data';
  };

  let { points, rValues }: { points: Point[]; rValues: number[] } = $props();

  let selectedR = $state(rValues[0]);

  const regimeColor: Record<string, string> = {
    stable: '#22c55e',           // green
    blending: '#eab308',         // amber
    contamination: '#ef4444',    // red
    insufficient_data: '#9ca3af' // gray — r was too far from the natural
                                  // activation scale to observe anything;
                                  // not a real "stable" measurement
  };

  let cohesionAxis = $derived([...new Set(points.map((p) => p.cohesion))].sort((a, b) => a - b));
  let crossCohesionAxis = $derived([...new Set(points.map((p) => p.cross_cohesion))].sort((a, b) => a - b));

  let slice = $derived(points.filter((p) => p.r === selectedR));
  let grid = $derived(
    cohesionAxis.map((cohesion) =>
      crossCohesionAxis.map((cc) => slice.find((p) => p.cohesion === cohesion && p.cross_cohesion === cc))
    )
  );

  const cellSize = 36;
  let width = $derived(crossCohesionAxis.length * cellSize);
  let height = $derived(cohesionAxis.length * cellSize);
</script>

<div class="flex flex-col gap-3 bg-gray-700 px-8 py-4 rounded-lg">
  <label class="flex items-center gap-2 text-sm text-gray-300">
    r =
    <select bind:value={selectedR} class="border px-2 py-1 bg-gray-600 rounded-xl border-gray-700">
      {#each rValues as r}
        <option  value={r}>{r}</option>
      {/each}
    </select>
  </label>

  <div class="flex gap-4 text-xs text-gray-300">
    {#each Object.entries(regimeColor) as [regime, color]}
      <span class="flex items-center gap-1">
        <span class="inline-block w-3 h-3 rounded-sm" style={`background:${color}`}></span>
        {regime}
      </span>
    {/each}
  </div>

  <svg viewBox={`0 0 ${width + 60} ${height + 30}`} class="max-w-96">
    <g transform="translate(60, 0)">
      {#each grid as row, i}
        {#each row as cell, j}
          {#if cell}
            <rect
              x={j * cellSize}
              y={i * cellSize}
              width={cellSize - 2}
              height={cellSize - 2}
              fill={regimeColor[cell.regime]}
            >
              <title>
                cohesion={cell.cohesion}, cross_cohesion={cell.cross_cohesion}, r={cell.r}
                {'\n'}intra={cell.intra_overlap.toFixed(3)}, cross={cell.cross_overlap.toFixed(3)}
              </title>
            </rect>
          {/if}
        {/each}
      {/each}
      {#each cohesionAxis as cohesion, i}
        <text x={-8} y={i * cellSize + cellSize / 2} font-size="10" text-anchor="end" dominant-baseline="middle">
          {cohesion}
        </text>
      {/each}
      {#each crossCohesionAxis as cc, j}
        <text x={j * cellSize + cellSize / 2} y={height + 14} font-size="10" text-anchor="middle">
          {cc}
        </text>
      {/each}
    </g>
  </svg>
</div>
