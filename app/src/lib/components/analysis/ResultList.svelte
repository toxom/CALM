<script lang="ts">
	import type { HybridResponse } from '$lib/api/client';
	import { clearResults } from '$lib/stores/results';
	
	let { results = [] } = $props<{ results: HybridResponse[] }>();
</script>

<div class=" shadow-lg p-0 md:p-6">
	<div class="flex justify-between items-center mb-4">
		<h2 class="text-2xl font-bold text-gray-200">Results</h2>
		{#if results.length > 0}
			<button
				onclick={clearResults}
				class="px-4 py-2 bg-red-100 text-red-700 rounded-lg hover:bg-red-200 transition text-sm"
			>
				Clear Results
			</button>
		{/if}
	</div>
	
	{#if results.length === 0}
		<p class="text-gray-500 text-center py-8">No results yet. Start by making a query above.</p>
	{:else}
		<div class="space-y-4">
			{#each results as result, index (index)}
				<div class="border border-gray-600 rounded-lg p-4 bg-gray-500/15">
				<div class="flex items-center gap-2 mb-3 py-2 overflow-x-auto">
					{#if result.used_sdm}
						<span class="px-3 py-1 inline-flex whitespace-nowrap items-center  bg-purple-100 text-purple-700 rounded-full text-sm font-medium">SDM</span>
					{/if}
					{#if result.used_llm}
						<span class="px-3 py-1 inline-flex whitespace-nowrap items-center  bg-blue-100 text-blue-700 rounded-full text-sm font-medium">LLM</span>
					{/if}
					{#if result.mode}
						<span class="px-3 py-1 inline-flex whitespace-nowrap items-center  bg-gray-100 text-gray-600 rounded-full text-sm">{result.mode}</span>
					{/if}
					<span class="ml-auto inline-flex whitespace-nowrap items-center gap-3 text-sm text-gray-400">
						{#if result.timestamp}
							{new Date(result.timestamp).toLocaleTimeString()}
						{/if}
						{#if result.processing_time_ms}
							· {result.processing_time_ms.toFixed(0)}ms
						{/if}
					</span>
				</div>
					
					{#if result.system1_result?.patterns && result.system1_result.patterns.length > 0}
						<div class="mb-4">
							<h4 class="text-sm font-semibold text-purple-700 mb-2">SDM retrieved ({result.system1_result.patterns.length}):</h4>
							<div class="space-y-2">
								{#each result.system1_result.patterns as pattern, idx (idx)}
									<div class="bg-purple-50 p-3 rounded">
										<p class="text-xs text-gray-600 mt-1">Similarity: {((pattern.similarity || 0) * 100).toFixed(1)}%</p>
										<div class="mt-2 bg-gray-200 rounded-full h-2">
											<div
												class="bg-purple-600 h-2 rounded-full transition-all duration-300"
												style="width: {Math.max((pattern.similarity || 0) * 100, 2)}%"
											></div>
										</div>
										
										<p class="text-sm overflow-y-auto max-h-[300px]">{pattern.text}</p>

									</div>
								{/each}
							</div>
						</div>
					{/if}
					
					<div class="bg-gray-50 p-4 rounded-lg">
						<h4 class="text-sm font-semibold text-blue-700 mb-2">Answer:</h4>
						<p class="text-gray-800 whitespace-pre-wrap leading-relaxed">{result.combined_answer || 'No answer provided'}</p>
					</div>
				</div>
			{/each}
		</div>
	{/if}
</div>