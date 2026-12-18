import { useCallback, useState } from 'react'

/**
 * The rendered width of an element, kept up to date, so a chart can draw at its real
 * pixel size (and its text at its real font size) instead of scaling a fixed viewBox.
 * `fallback` until the element is measured (and in environments that don't lay out).
 */
export function useWidth<T extends HTMLElement>(fallback: number) {
  const [width, setWidth] = useState(fallback)
  const ref = useCallback((element: T | null) => {
    if (!element) return
    const measure = () => {
      const measured = element.getBoundingClientRect().width
      if (measured > 0) setWidth(Math.round(measured))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}
