/** The requested address as the reader typed it, decoded where it can be (shown as text only). */
export function shownAddress(pathname: string, search: string): string {
  const raw = pathname + search;
  try {
    return decodeURI(raw);
  } catch {
    return raw; // a malformed escape: show it undecoded rather than nothing
  }
}
