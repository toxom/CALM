<script lang="ts">
	// Reusable multi-series SVG line chart. No chart library dependency --
	// built from scratch so it doesn't assume recharts/chart.js/etc. is
	// already installed in this SvelteKit app.

	type Point = { x: number; y: number };
	type Series = { label: string; color?: string; points: Point[] };

	let {
		series = [],
		xLabel = '',
		yLabel = '',
		logX = false,
		width = 640,
		height = 360,
		yDomain = null as [number, number] | null
	}: {
		series: Series[];
		xLabel?: string;
		yLabel?: string;
		logX?: boolean;
		width?: number;
		height?: number;
		yDomain?: [number, number] | null;
	} = $props();

	const palette = ['#0d9488', '#dc2626', '#2563eb', '#d97706', '#7c3aed', '#059669'];

	const margin = { top: 20, right: 20, bottom: 48, left: 56 };
	const plotW = $derived(width - margin.left - margin.right);
	const plotH = $derived(height - margin.top - margin.bottom);

	const allPoints = $derived(series.flatMap((s) => s.points));

	const xMinRaw = $derived(allPoints.length ? Math.min(...allPoints.map((p) => p.x)) : 0);
	const xMaxRaw = $derived(allPoints.length ? Math.max(...allPoints.map((p) => p.x)) : 1);
	const yMin = $derived(yDomain ? yDomain[0] : allPoints.length ? Math.min(0, ...allPoints.map((p) => p.y)) : 0);
	const yMax = $derived(yDomain ? yDomain[1] : allPoints.length ? Math.max(...allPoints.map((p) => p.y)) : 1);

	function xScale(x: number): number {
		if (logX) {
			const lo = Math.log10(Math.max(xMinRaw, 1e-9));
			const hi = Math.log10(Math.max(xMaxRaw, 1e-9));
			const v = Math.log10(Math.max(x, 1e-9));
			return hi === lo ? 0 : ((v - lo) / (hi - lo)) * plotW;
		}
		return xMaxRaw === xMinRaw ? 0 : ((x - xMinRaw) / (xMaxRaw - xMinRaw)) * plotW;
	}

	function yScale(y: number): number {
		return yMax === yMin ? plotH : plotH - ((y - yMin) / (yMax - yMin)) * plotH;
	}

	function linePath(points: Point[]): string {
		const sorted = [...points].sort((a, b) => a.x - b.x);
		return sorted.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.x).toFixed(2)} ${yScale(p.y).toFixed(2)}`).join(' ');
	}

	function niceTicks(min: number, max: number, count = 5): number[] {
		if (min === max) return [min];
		const step = (max - min) / (count - 1);
		return Array.from({ length: count }, (_, i) => min + i * step);
	}

	const yTicks = $derived(niceTicks(yMin, yMax, 5));
	const xTickValues = $derived(
		logX
			? Array.from(new Set(allPoints.map((p) => p.x))).sort((a, b) => a - b)
			: niceTicks(xMinRaw, xMaxRaw, Math.min(6, new Set(allPoints.map((p) => p.x)).size || 1))
	);
</script>

<div class="inline-block">
	<svg {width} {height} role="img" aria-label={`Line chart: ${yLabel} vs ${xLabel}`}>
		<g transform={`translate(${margin.left},${margin.top})`}>
			<!-- gridlines + y ticks -->
			{#each yTicks as t}
				<line x1="0" x2={plotW} y1={yScale(t)} y2={yScale(t)} stroke="#e5e7eb" stroke-width="1" />
				<text x="-8" y={yScale(t)} text-anchor="end" dominant-baseline="middle" font-size="11" fill="#6b7280">
					{t.toFixed(2)}
				</text>
			{/each}

			<!-- x ticks -->
			{#each xTickValues as t}
				<text x={xScale(t)} y={plotH + 20} text-anchor="middle" font-size="11" fill="#6b7280">
					{t}
				</text>
				<line x1={xScale(t)} x2={xScale(t)} y1={plotH} y2={plotH + 4} stroke="#9ca3af" stroke-width="1" />
			{/each}

			<!-- axes -->
			<line x1="0" x2={plotW} y1={plotH} y2={plotH} stroke="#9ca3af" stroke-width="1" />
			<line x1="0" x2="0" y1="0" y2={plotH} stroke="#9ca3af" stroke-width="1" />

			<!-- axis labels -->
			<text x={plotW / 2} y={plotH + 40} text-anchor="middle" font-size="12" fill="#374151">{xLabel}</text>
			<text
				x={-plotH / 2}
				y={-40}
				transform="rotate(-90)"
				text-anchor="middle"
				font-size="12"
				fill="#374151"
			>
				{yLabel}
			</text>

			<!-- series -->
			{#each series as s, i}
				{@const color = s.color ?? palette[i % palette.length]}
				<path d={linePath(s.points)} fill="none" stroke={color} stroke-width="2" />
				{#each s.points as p}
					<circle cx={xScale(p.x)} cy={yScale(p.y)} r="3.5" fill={color}>
						<title>{s.label}: x={p.x}, y={p.y.toFixed(4)}</title>
					</circle>
				{/each}
			{/each}
		</g>
	</svg>

	{#if series.length > 1}
		<div class="flex flex-wrap gap-4 mt-2 px-2">
			{#each series as s, i}
				<div class="flex items-center gap-1.5 text-xs text-gray-600">
					<span class="w-3 h-3 rounded-sm inline-block" style={`background:${s.color ?? palette[i % palette.length]}`}></span>
					{s.label}
				</div>
			{/each}
		</div>
	{/if}
</div>