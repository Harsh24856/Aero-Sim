/** Calls `fn` at most once every `ms`, always ending on the newest value. */
export function throttle<T>(ms: number, fn: (value: T) => void) {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let last = -Infinity;
  let latest: T;
  const run = () => { timer = null; last = Date.now(); fn(latest); };
  const push = (value: T) => {
    latest = value;
    if (timer) return;
    const wait = last + ms - Date.now();
    if (wait <= 0) run();
    else timer = setTimeout(run, wait);
  };
  push.cancel = () => { if (timer) clearTimeout(timer); timer = null; };
  return push;
}
