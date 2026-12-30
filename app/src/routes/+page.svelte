<script lang="ts">
	import QueryEngine from '$lib/components/navigation/QueryEngine.svelte';
	import ResultList from '$lib/components/analysis/ResultList.svelte';
	import Toast from '$lib/components/navigation/Toast.svelte';
	import { results, addResult } from '$lib/stores/results';
	import { currentMode } from '$lib/stores/app';
	import { showToast } from '$lib/stores/toast';
	import { hybridQuery } from '$lib/api/client';
	import { slide } from 'svelte/transition';
	import { queryEngineVisible } from '$lib/stores/ui';
	
async function handleQuery(query: string, useSystem2: boolean, model: string) {
    console.log('handleQuery called', { query, useSystem2, model });
    try {
        showToast('Searching memory...', 'info');
        console.log('calling hybridQuery...');
        const result = await hybridQuery(query, $currentMode, useSystem2, true, 0.5, model);
        console.log('hybridQuery result:', result);
        addResult({ ...result, timestamp: Date.now(), mode: $currentMode });
        setTimeout(() => showToast('Query completed!', 'success'), 100);
    } catch (error) {
        console.error('hybridQuery error:', error);
        showToast('Query failed: ' + (error as Error).message, 'error');
    }
}
</script>

<div class="space-y-6">
	<div class="px-2 md:px-6">
		<ResultList results={$results} />
	</div>

	{#if $queryEngineVisible}
		<div class="sticky bottom-0 z-10" transition:slide={{ duration: 200 }}>
			<QueryEngine onQuery={handleQuery} />
		</div>
	{/if}
</div>

<Toast />