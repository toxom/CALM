<script lang="ts">
	import '../app.css';
	import Header from '$lib/components/navigation/Header.svelte';
	import Sidebar from '$lib/components/navigation/Sidebar.svelte';
	import Footer from '$lib/components/navigation/Footer.svelte';
	import favicon from '$lib/assets/favicon.svg';

	let { children } = $props();
</script>

<svelte:head><link rel="icon" href={favicon} /></svelte:head>

<div class="h-screen flex flex-col">
	<Header />
	<div class="flex flex-col-reverse md:flex-row flex-1 overflow-hidden bg-gradient-to-r from-gray-900 via-gray-800 to-gray-900">
		<div class="sticky top-0 md:h-full flex-shrink-0  text-white md:p-0  flex items-center gap-4">
			<Sidebar />
		</div>
		<main class="flex-1 px-0 bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900 overflow-y-auto pt-0">
			{@render children()}
		</main>
	</div>
	<Footer />
</div>