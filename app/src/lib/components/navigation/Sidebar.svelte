<script lang="ts">
	import { page } from '$app/stores';
	import { 
		queryEngineVisible, 
		addPatternVisible, 
		capacityVisible, 
		savedSweepsVisible, 
		logToolsVisible } from '$lib/stores/ui';
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';

	let isOpen = $state(false);

	const navItems = [
		{ href: '/', label: 'Query Engine', icon: 'bolt' },
		{ href: '/patterns', label: 'Stored Patterns', icon: 'grid' },
		{ href: '/phase-diagram', label: 'Phase Diagram', icon: 'chart' },
		{ href: '/benchmark', label: 'Benchmark', icon: 'beaker' },
		{ href: '/logs', label: 'Results Log', icon: 'file' }
	] as const;

	const toggles = {
		'/': queryEngineVisible,
		'/patterns': addPatternVisible,
		'/benchmark': capacityVisible,
		'/phase-diagram': savedSweepsVisible,
		'/logs': logToolsVisible
	} as const;

	let hiddenPanels = $derived<Record<string, boolean>>({
		'/': !$queryEngineVisible,
		'/patterns': !$addPatternVisible,
		'/benchmark': !$capacityVisible,
		'/phase-diagram': !$savedSweepsVisible,
		'/logs': !$logToolsVisible
	});

	function navigate(href: (typeof navItems)[number]['href']) {
		const toggle = toggles[href as keyof typeof toggles];
		if (toggle && $page.url.pathname === href) {
			toggle.update((v) => !v);
			return;
		}
		goto(resolve(href));
	}
</script>

<aside
	class="transition-all duration-300 z-50 md:h-full md:p-0 pt-2 w-full {isOpen ? 'md:w-64' : 'md:w-16'}"
	onmouseenter={() => (isOpen = true)}
	onmouseleave={() => (isOpen = false)}
>
<nav class="flex flex-row md:flex-col md:overflow-hidden ">
	{#each navItems as item (item.href)}
<button
	onclick={() => navigate(item.href)}
	class="flex-1 md:flex-none md:w-full md:h-14 h-10 md:p-0 flex items-center justify-center md:justify-start transition {$page.url.pathname === item.href ? 'bg-teal-100 text-teal-700 font-semibold rounded-lg' : 'hover:bg-gray-900 text-gray-500'}"
class:opacity-60={hiddenPanels[item.href]}>
			<span class="w-16 flex items-center justify-center flex-shrink-0">
					{#if item.icon === 'bolt'}
						<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
							<path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>
						</svg>
					{:else if item.icon === 'grid'}
						<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
							<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>
							<rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>
						</svg>
					{:else if item.icon === 'chart'}
						<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
							<line x1="18" y1="20" x2="18" y2="10"/>
							<line x1="12" y1="20" x2="12" y2="4"/>
							<line x1="6" y1="20" x2="6" y2="14"/>
						</svg>
					{:else if item.icon === 'beaker'}
						<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
							<path d="M9 2v6L4 20a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2l-5-12V2"/>
							<path d="M9 2h6"/>
							<path d="M6 14h12"/>
						</svg>
					{:else if item.icon === 'file'}
						<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
							<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
							<polyline points="14 2 14 8 20 8"/>
							<line x1="16" y1="13" x2="8" y2="13"/>
							<line x1="16" y1="17" x2="8" y2="17"/>
							<polyline points="10 9 9 9 8 9"/>
						</svg>
					{/if}
				</span>
				{#if isOpen}
					<span class="hidden md:inline whitespace-nowrap">{item.label}</span>
				{/if}
			</button>
		{/each}
	</nav>
</aside>