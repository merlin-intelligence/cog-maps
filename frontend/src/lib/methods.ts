const METHOD_LABELS: Record<string, string> = {
  spectral_attention: 'Spectral attention',
  semantic_bridge: 'Semantic bridge',
  supported_diversity: 'Supported diversity',
}

/** A graph method's name for people: "semantic_bridge" → "Semantic bridge". */
export function methodLabel(method: string): string {
  return METHOD_LABELS[method] ?? method.replaceAll('_', ' ')
}
