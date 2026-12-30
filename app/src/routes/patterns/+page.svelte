<script lang="ts">
	import Toast from '$lib/components/navigation/Toast.svelte';
	import PatternClusters from '$lib/components/visualization/PatternClusters.svelte';
	import PatternHeatmap from '$lib/components/visualization/PatternHeatmap.svelte';
	import { listPatterns, clearPatterns, storePattern, deletePattern} from '$lib/api/client';
	import { currentMode } from '$lib/stores/app';
	import { showToast } from '$lib/stores/toast';
	import { onMount } from 'svelte';
	import { slide } from 'svelte/transition';
	import { addPatternVisible } from '$lib/stores/ui';

	let patterns = $state<any[]>([]);
	let newPatternText = $state('');
	let loading = $state(false);
	let fileInput: HTMLInputElement;
	let activeTab = $state<'list' | 'clusters' | 'heatmap'>('list');
	let showClear = $state(false);

	const tabs = [
		{ id: 'list', label: 'Stored Patterns' },
		{ id: 'clusters', label: 'Similarity Clusters' },
		{ id: 'heatmap', label: 'Activation Heatmap' }
	] as const;
	
	async function loadPatterns() {
		loading = true;
		try {
			const data = await listPatterns();
			patterns = data.patterns;
		} catch {
			showToast('Failed to load patterns', 'error');
		} finally {
			loading = false;
		}
	}

	async function handleStorePattern() {
		if (!newPatternText.trim()) return;
		try {
			await storePattern(newPatternText, $currentMode);
			showToast('Pattern stored successfully!');
			newPatternText = '';
			loadPatterns();
		} catch {
			showToast('Failed to store pattern', 'error');
		}
	}

	async function handleDeletePattern(pattern_id: string) {
        try {
            await deletePattern(pattern_id);
            showToast('Pattern deleted');
            loadPatterns();
        } catch {
            showToast('Failed to delete pattern', 'error');
        }
    }

	function handleFileSelect(event: Event) {
		const target = event.target as HTMLInputElement;
		const file = target.files?.[0];
		if (file) {
			showToast(`Processing ${file.name}...`, 'info');
		}
	}

	function triggerFileUpload(type: string) {
		fileInput.accept = type === 'all' 
			? '.pdf,.csv,.xlsx,.doc,.docx,.txt'
			: type === 'pdf' ? '.pdf' 
			: type === 'csv' ? '.csv,.xlsx' 
			: type === 'doc' ? '.doc,.docx' : '.txt';
		fileInput.click();
	}

	async function handleClearPatterns() {
		if (!confirm('Clear all patterns?')) return;
		try {
			await clearPatterns();
			showToast('All patterns cleared');
			patterns = [];
		} catch {
			showToast('Failed to clear patterns', 'error');
		}
	}

	onMount(() => {
		loadPatterns();
	});
</script>

<div class="max-w-7xl mx-auto space-y-6 min-h-full flex flex-col">


	<!-- Visualization -->
	<div class="bg-gray-800 rounded-lg shadow-lg px-4 py-2 md:p-6">
	<div class="sticky top-0 z-20 bg-gray-800 flex flex-col gap-2 justify-between -mx-4 px-4 md:-mx-6 md:px-6 pb-2 mb-4 border-b border-gray-700">
			<!-- <h2 class="text-2xl font-bold text-gray-100">Memory Visualization</h2> -->
<div class="flex gap-1 rounded-lg p-1 overflow-x-auto ">
	{#each tabs as tab (tab.id)}
		<button
onclick={() => {
	if (tab.id === 'list' && activeTab === 'list') {
		showClear = !showClear;
	} else {
		activeTab = tab.id;
	}
}}
			class="flex items-center gap-2 px-3 md:px-4 py-1.5 rounded-md text-sm font-medium transition whitespace-nowrap {activeTab === tab.id ? 'bg-teal-600 shadow-sm text-white' : 'text-gray-500 hover:text-gray-300'}"
			aria-label={tab.label}
			title={tab.label}
		>
			<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" class="flex-shrink-0">
				{#if tab.id === 'list'}
					<line x1="8" y1="6" x2="21" y2="6" />
					<line x1="8" y1="12" x2="21" y2="12" />
					<line x1="8" y1="18" x2="21" y2="18" />
					<line x1="3" y1="6" x2="3.01" y2="6" />
					<line x1="3" y1="12" x2="3.01" y2="12" />
					<line x1="3" y1="18" x2="3.01" y2="18" />
				{:else if tab.id === 'clusters'}
					<circle cx="7" cy="7" r="2.5" />
					<circle cx="17" cy="9" r="2.5" />
					<circle cx="10" cy="17" r="2.5" />
					<circle cx="18" cy="18" r="1.5" />
				{:else}
					<rect x="3" y="3" width="8" height="8" fill="currentColor" fill-opacity="0.35" />
					<rect x="13" y="3" width="8" height="8" fill="currentColor" fill-opacity="0.8" />
					<rect x="3" y="13" width="8" height="8" fill="currentColor" fill-opacity="0.6" />
					<rect x="13" y="13" width="8" height="8" fill="currentColor" fill-opacity="0.15" />
				{/if}
			</svg>
<span class={activeTab === tab.id ? '' : 'hidden md:inline'}>{tab.label}</span>
{#if tab.id === 'list' && activeTab === 'list'}
	<span class="px-1.5 py-0.5 rounded-full bg-teal-800 text-teal-100 text-xs leading-none">{patterns.length}</span>
{/if}
		</button>
	{/each}
</div>
		</div>
{#if activeTab === 'list'}
	{#if showClear}
		<div class="flex justify-end items-center mb-4">
			<button
				onclick={handleClearPatterns}
				class="px-4 py-2 bg-red-500/10 text-red-400 rounded-lg hover:bg-red-500/20 transition"
			>
				Clear All
			</button>
		</div>
	{/if}

	{#if loading}
		<p class="text-gray-500 text-center py-8">Loading patterns...</p>
	{:else if patterns.length === 0}
		<p class="text-gray-500 text-center py-8">No patterns stored yet</p>
	{:else}
		<div class="space-y-3">
			{#each patterns as pattern, idx (pattern.pattern_id || idx)}
				<div class="border border-gray-900 bg-gray-700 rounded-lg p-4">
					<p class="text-gray-300 font-medium overflow-y-auto max-h-[300px] break-words [overflow-wrap:anywhere]">
						{pattern.text}
					</p>
					<div class="mt-2 flex items-center justify-between gap-3">
						<div class="min-w-0 text-sm text-gray-500 break-all">
							ID: {pattern.pattern_id} | Mode: {pattern.mode}
						</div>
						<button
							onclick={() => handleDeletePattern(pattern.pattern_id)}
							class="flex-shrink-0 p-2 rounded-lg text-gray-400 hover:text-red-400 hover:bg-red-500/10 transition"
							aria-label="Delete pattern"
							title="Delete"
						>
							<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
								<polyline points="3 6 5 6 21 6" />
								<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
								<path d="M10 11v6" />
								<path d="M14 11v6" />
								<path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
							</svg>
						</button>
					</div>
				</div>
			{/each}
		</div>
	{/if}
	{#if $addPatternVisible && activeTab === 'list'}
		<div
			class="sticky -mx-4 md:-mx-6 bottom-0 mt-auto z-10 bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 backdrop-blur  p-3 space-y-3 shadow-lg rounded-t-2xl border-t border-gray-600"			
			transition:slide={{ duration: 200 }}
		>
			<textarea
				bind:value={newPatternText}
				placeholder="Enter text to store as a pattern..."
				class="w-full px-4 py-3 bg-gray-900 text-white border border-gray-700 rounded-xl outline-none focus:ring-1 focus:ring-teal-500/50 resize-none"
				rows="2"
			></textarea>
			<div class="flex gap-2 items-center justify-between py-0 my-0">
				<button
					onclick={handleStorePattern}
					class="px-6 py-2 bg-gradient-to-r from-teal-600 to-teal-800 text-white rounded-lg hover:from-teal-700 hover:to-teal-900 transition font-semibold"
				>
					Store Pattern
				</button>
				<button
					onclick={() => triggerFileUpload('all')}
					class="px-4 py-2 bg-teal-900/40 text-teal-300 rounded-lg hover:bg-teal-900/60 transition"
				>
					Upload File
				</button>
			</div>
			<input type="file" bind:this={fileInput} onchange={handleFileSelect} class="hidden" />
		</div>
	{/if}



{:else if activeTab === 'clusters'}
			<PatternClusters />
		{:else}
			<PatternHeatmap />
		{/if}
	</div>
</div>

<Toast />