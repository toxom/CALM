<script lang="ts">
	import { onMount } from 'svelte';

	const API_BASE = import.meta.env.PUBLIC_API_BASE || 'http://localhost:8000';

	interface PatternActivation {
		pattern_id: string;
		text: string;
		mode: string;
		activated_count: number;
		activated_locations: number[];
		activation_rate: number;
	}

	interface HeatmapData {
		heatmap: PatternActivation[];
		num_locations: number;
		vector_dim: number;
	}

	const COLORS = [
		'#7F77DD', '#1D9E75', '#D85A30',
		'#D4537E', '#378ADD', '#639922',
		'#BA7517', '#E24B4A', '#888780'
	];

	let data = $state<HeatmapData | null>(null);
	let loading = $state(false);
	let error = $state('');
	let hoveredLocation = $state<number | null>(null);
	let hoveredPattern = $state<string | null>(null);

	const COLS = 40;

	async function loadActivations() {
		loading = true;
		error = '';
		try {
			const res = await fetch(`${API_BASE}/llm/patterns/activations`);
			const json = await res.json();
			if (json.heatmap) {
				data = json;
			} else {
				error = json.message || 'No data';
			}
		} catch {
			error = 'Failed to load activations';
		} finally {
			loading = false;
		}
	}

	// Built once per load: which patterns activate each location.
	const owners = $derived.by(() => {
		if (!data) return [] as number[][];
		const out: number[][] = Array.from({ length: data.num_locations }, () => []);
		data.heatmap.forEach((p, pi) => {
			for (const loc of p.activated_locations) if (loc >= 0 && loc < out.length) out[loc].push(pi);
		});
		return out;
	});
	const maxCount = $derived(Math.max(1, ...owners.map((o) => o.length)));
	const hoveredIndex = $derived(
		data && hoveredPattern ? data.heatmap.findIndex((p) => p.pattern_id === hoveredPattern) : -1
	);

	// Number of patterns using a location -> teal intensity (0 = nearly invisible).
	function shade(count: number): string {
		if (count === 0) return 'rgba(148, 163, 184, 0.12)';
		const t = Math.sqrt(count / maxCount);
		return `rgba(29, 158, 117, ${(0.25 + 0.75 * t).toFixed(3)})`;
	}

	function cellColor(i: number): string {
		if (hoveredIndex >= 0) {
			return owners[i].includes(hoveredIndex) ? COLORS[hoveredIndex % COLORS.length] : 'rgba(148, 163, 184, 0.08)';
		}
		return shade(owners[i].length);
	}

	function cellLabel(i: number): string {
		if (!data) return '';
		const names = owners[i].map((pi) => data!.heatmap[pi].text.slice(0, 30));
		return names.length ? `Location ${i}: ${owners[i].length} pattern${owners[i].length === 1 ? '' : 's'} (${names.join(', ')})` : `Location ${i}: inactive`;
	}

	const usedLocations = $derived(owners.filter((o) => o.length > 0).length);
	const sharedLocations = $derived(owners.filter((o) => o.length > 1).length);

	onMount(loadActivations);
</script>

<div style="padding: 1rem 0;">
	<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem;">
		<div style="font-size: 13px; color: var(--color-text-secondary, #666);">
			{#if data}
				{data.num_locations} memory locations · {data.heatmap.length} patterns ·
				{usedLocations} used · {sharedLocations} shared by 2+ patterns
			{/if}
		</div>
		<button onclick={loadActivations} class="btn-refresh">
			<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
				<polyline points="23 4 23 10 17 10" />
				<polyline points="1 20 1 14 7 14" />
				<path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15" />
			</svg>
			Refresh
		</button>
	</div>

	{#if loading}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary, #666); font-size: 14px;">Loading activations…</div>
	{:else if error}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary, #666); font-size: 14px;">{error}</div>
	{:else if !data || data.heatmap.length === 0}
		<div style="height: 360px; display: flex; align-items: center; justify-content: center; color: var(--color-text-secondary, #666); font-size: 14px;">No patterns stored yet</div>
	{:else}
		<!-- Legend: hover a pattern to show only its locations -->
		<div style="display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px;">
			{#each data.heatmap as pattern, i (pattern.pattern_id)}
				<button
					style="display: flex; align-items: center; gap: 6px; font-size: 12px; padding: 3px 8px; border-radius: 99px; border: 1px solid {hoveredPattern === pattern.pattern_id ? COLORS[i % COLORS.length] : 'transparent'}; background: {hoveredPattern === pattern.pattern_id ? COLORS[i % COLORS.length] + '22' : 'transparent'}; cursor: pointer; transition: all 0.15s;"
					onmouseenter={() => (hoveredPattern = pattern.pattern_id)}
					onmouseleave={() => (hoveredPattern = null)}
				>
					<span style="width: 8px; height: 8px; border-radius: 50%; background: {COLORS[i % COLORS.length]}; flex-shrink: 0;"></span>
					<span style="color: var(--color-text-secondary, #666);">
						{pattern.text.length > 28 ? pattern.text.slice(0, 28) + '…' : pattern.text}
					</span>
					<span style="color: var(--color-text-tertiary, #999); font-size: 11px;">{(pattern.activation_rate * 100).toFixed(0)}%</span>
				</button>
			{/each}
		</div>

		<!-- Scale -->
		<div style="display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-text-tertiary, #999); margin-bottom: 8px;">
			<span>0 patterns</span>
			<span style="width: 120px; height: 8px; border-radius: 4px; background: linear-gradient(to right, rgba(148,163,184,0.12), rgba(29,158,117,0.25), rgba(29,158,117,1));"></span>
			<span>{maxCount} patterns</span>
			<span style="margin-left: 8px;">Hover a pattern above to see only its locations.</span>
		</div>

		<div style="border: 1px solid #475569; border-radius: 12px; overflow: hidden; background: #1e293b; padding: 12px;">
			<div style="display: grid; grid-template-columns: repeat({COLS}, 1fr); gap: 2px;">
				{#each Array(data.num_locations) as _, i (i)}
					<div
						title={cellLabel(i)}
						style="aspect-ratio: 1; border-radius: 2px; background: {cellColor(i)}; outline: {hoveredLocation === i ? '1px solid #fff' : 'none'};"
						onmouseenter={() => (hoveredLocation = i)}
						onmouseleave={() => (hoveredLocation = null)}
						role="presentation"
					></div>
				{/each}
			</div>
		</div>

		{#if hoveredLocation !== null}
			<div style="margin-top: 8px; font-size: 12px; color: var(--color-text-secondary, #666); min-height: 20px;">
				{cellLabel(hoveredLocation)}
			</div>
		{/if}
	{/if}
</div>
