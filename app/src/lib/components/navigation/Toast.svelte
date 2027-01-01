<script lang="ts">
	import { toast } from '$lib/stores/toast';
</script>

{#if $toast.show}
	<div class="fixed bottom-4 right-6 z-50 animate-slide-in">
		<div class="px-6 py-4 rounded-lg shadow-lg {$toast.type === 'success' ? 'bg-green-500' : $toast.type === 'error' ? 'bg-red-500' : 'bg-blue-500'} text-white">
			<div class="flex items-center gap-3">
				<span class="text-xl">
					{#if $toast.type === 'success'}✓{:else if $toast.type === 'error'}✗{:else}ℹ{/if}
				</span>
				<p class="font-medium">{$toast.message}</p>
			</div>
		</div>
	</div>
{/if}

<style>
	@keyframes slide-in {
		from {
			transform: translateX(100%);
			opacity: 0;
		}
		to {
			transform: translateX(0);
			opacity: 1;
		}
	}
	
	.animate-slide-in {
		animation: slide-in 0.3s ease-out;
	}
</style>