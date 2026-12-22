import { useRef } from "react";

/** The previous object while its content is unchanged. Every live frame is parsed into new
 *  objects, and memoised panels would redraw for each of them. */
export function useStable<T>(value: T): T {
  const ref = useRef<{ json: string | undefined; value: T } | null>(null);
  const json = JSON.stringify(value);
  if (!ref.current || ref.current.json !== json) ref.current = { json, value };
  return ref.current.value;
}
