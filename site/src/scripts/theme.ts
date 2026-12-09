/*
 * Shared theme constants for the module scripts (toggle + before-swap sync).
 * The inline no-FOUC bootstrap in BaseLayout.astro cannot import modules, so
 * it repeats these two hex values — keep all three places in sync. They are
 * the --color-bg tokens resolved to hex for <meta name="theme-color">:
 * light hsl(0 8% 98%), dark hsl(0 8% 4%).
 */
export const THEME_COLOR: Record<string, string> = {
  light: "#faf9f9",
  dark: "#0b0909",
};

/** Stored preference ("theme" key, shared with the sibling sites) or system fallback. */
export function preferredTheme(): "light" | "dark" {
  const stored = localStorage.getItem("theme");
  if (stored === "light" || stored === "dark") return stored;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
