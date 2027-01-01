<script lang="ts">
	import { page } from '$app/stores';
	import { navItems } from '$lib/navItems';
	import ConfigModal from '$lib/components/navigation/ConfigModal.svelte';
	import { results } from '$lib/stores/results';

	let showConfig = $state(false);

	let title = $derived(
		navItems.find((i) =>
			i.href === '/' ? $page.url.pathname === '/' : $page.url.pathname.startsWith(i.href)
		)?.label ?? ''
	);
</script>

<header class="bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900 text-white px-6 py-4 shadow-lg flex items-center gap-4">
	<h1 class="text-xl font-semibold">CALM</h1>
{#if title}
	<span class="text-gray-600">/</span>
	<h2 class="text-lg text-gray-300">{title}</h2>
	{#if $page.url.pathname.startsWith('/logs')}
		<span class="px-2 py-0.5 rounded-full bg-teal-800 text-teal-100 text-xs leading-none">{$results.length}</span>
	{/if}
{/if}

	<button
		onclick={() => (showConfig = true)}
		class="ml-auto p-2 rounded-lg text-gray-400 hover:text-white hover:bg-gray-700/50 transition"
		aria-label="Open configuration"
		title="Configuration"
	>
		<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
			<circle cx="12" cy="12" r="3" />
			<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
		</svg>
	</button>
</header>

{#if showConfig}
	<ConfigModal onClose={() => (showConfig = false)} />
{/if}