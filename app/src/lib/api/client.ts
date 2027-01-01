import { PUBLIC_API_BASE } from '$env/static/public';

const API_BASE = PUBLIC_API_BASE || 'http://localhost:8000';

export interface ModeResponse {
	mode: string;
	message: string;
}

export interface StorePatternResponse {
	pattern_id: string;
	activated_locations: number;
	mode: string;
}

export interface Pattern {
	text: string;
	similarity: number;
}

export interface RecallResponse {
	recalled_patterns: Pattern[];
	recall_time_ms: number;
	confidence: number;
}

export interface HybridResponse {
	used_sdm: boolean;
	used_llm: boolean;
	processing_time_ms: number;
	system1_result?: {
		patterns: Pattern[];
		mode?: string;
	};
	combined_answer: string;
	timestamp?: number;
	mode?: string;
}

export interface StoredPattern {
	pattern_id: string;
	text: string;
	mode: string;
}

export interface ListPatternsResponse {
	total_patterns: number;
	patterns: StoredPattern[];
}

export async function setMode(mode: string): Promise<ModeResponse> {
	const response = await fetch(`${API_BASE}/config/mode`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ mode })
	});
	return response.json();
}

export async function storePattern(text: string, mode: string): Promise<StorePatternResponse> {
	const response = await fetch(`${API_BASE}/llm/store`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ text, mode })
	});
	return response.json();
}

export async function recallPatterns(query: string, mode: string, top_k: number = 5): Promise<RecallResponse> {
	const response = await fetch(`${API_BASE}/llm/recall`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ query, mode, top_k })
	});
	return response.json();
}

export async function hybridQuery(
	query: string,
	mode: string,
	use_llm: boolean = true,
	use_sdm: boolean = true,
	sdm_threshold: number = 0.5,
	model: string = ''
): Promise<HybridResponse> {
	const response = await fetch(`${API_BASE}/llm/hybrid`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ query, use_sdm, use_llm, mode, sdm_threshold, model })
	});
	return response.json();
}

export async function listPatterns(): Promise<ListPatternsResponse> {
	const response = await fetch(`${API_BASE}/llm/patterns`);
	return response.json();
}

export async function clearPatterns(): Promise<{ message: string }> {
	const response = await fetch(`${API_BASE}/llm/clear`, { method: 'DELETE' });
	return response.json();
}

export async function deletePattern(pattern_id: string): Promise<{ success: boolean }> {
	const response = await fetch(`${API_BASE}/llm/patterns/${pattern_id}`, {
		method: 'DELETE'
	});
	return response.json();
}