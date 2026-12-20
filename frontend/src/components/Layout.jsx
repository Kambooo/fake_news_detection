import { Suspense, useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useTheme } from "../theme/ThemeContext";
import PageErrorBoundary from "./PageErrorBoundary";
import { Skeleton, SkeletonCard } from "./Skeleton";

// 24x24 stroke icons (paths only); drawn by <Icon>.
const ICONS = {
  analyze: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-4.35-4.35",
  compare: "M4 6h7M4 12h7M4 18h7M15 4v16M19 8l-4-4-4 4",
  explain: "M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z",
  claims: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M9 15l2 2 4-4",
  dashboard: "M4 4h7v7H4zM13 4h7v4h-7zM13 10h7v10h-7zM4 13h7v7H4z",
  analytics: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  history: "M12 8v4l3 2M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5",
  models: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5",
  about: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM12 16v-5M12 8h.01",
  sun: "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10zM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
  moon: "M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z",
  menu: "M3 6h18M3 12h18M3 18h18",
  close: "M18 6L6 18M6 6l12 12",
};

function Icon({ name, className = "h-5 w-5" }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <path d={ICONS[name]} />
    </svg>
  );
}

const NAV_GROUPS = [
  {
    label: "Analyze",
    items: [
      { to: "/", label: "Analyze article", icon: "analyze", end: true },
      { to: "/compare", label: "Compare models", icon: "compare" },
      { to: "/explainability", label: "Explainability", icon: "explain" },
      { to: "/claims", label: "Claim check", icon: "claims" },
    ],
  },
  {
    label: "Insights",
    items: [
      { to: "/dashboard", label: "Dashboard", icon: "dashboard" },
      { to: "/analytics", label: "Analytics", icon: "analytics" },
      { to: "/history", label: "History", icon: "history" },
    ],
  },
  {
    label: "Reference",
    items: [
      { to: "/models", label: "Model performance", icon: "models" },
      { to: "/about", label: "About & methodology", icon: "about" },
    ],
  },
];

function Sidebar({ onNavigate }) {
  const { theme, toggleTheme } = useTheme();

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 px-5 py-5">
        <img src="/favicon.svg" alt="" className="h-7 w-7" />
        <span className="text-lg font-bold">Fake News Detector</span>
      </div>

      <nav className="flex-1 space-y-6 overflow-y-auto px-3 py-2">
        {NAV_GROUPS.map((group) => (
          <div key={group.label}>
            <p className="px-3 pb-2 text-xs font-semibold uppercase tracking-wide text-ink-2">
              {group.label}
            </p>
            <ul className="space-y-1">
              {group.items.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.end}
                    onClick={onNavigate}
                    className={({ isActive }) =>
                      `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                        isActive
                          ? "bg-accent/10 text-accent"
                          : "text-ink hover:bg-surface-2"
                      }`
                    }
                  >
                    <Icon name={item.icon} />
                    {item.label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>

      <div className="border-t border-line p-3">
        <button
          onClick={toggleTheme}
          className="flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium text-ink transition hover:bg-surface-2"
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
        >
          <Icon name={theme === "dark" ? "sun" : "moon"} />
          {theme === "dark" ? "Light theme" : "Dark theme"}
        </button>
      </div>
    </div>
  );
}

/** Shown while a page's code downloads (every page but Analyze loads on its first visit). */
function PageLoading() {
  return (
    <div className="page">
      <Skeleton className="mb-8 h-10 w-72 max-w-full" />
      <SkeletonCard lines={6} />
    </div>
  );
}

function Layout() {
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();

  // Escape closes the menu drawer, like the modals.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <div className="min-h-screen md:flex">
      {/* Desktop sidebar */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 border-r border-line bg-surface md:block">
        <Sidebar />
      </aside>

      {/* Mobile top bar + drawer */}
      <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-line bg-surface px-4 py-3 md:hidden">
        <button onClick={() => setOpen(true)} aria-label="Open menu">
          <Icon name="menu" className="h-6 w-6" />
        </button>
        <span className="font-bold">Fake News Detector</span>
      </header>

      {open && (
        <div className="fixed inset-0 z-30 md:hidden">
          <div
            className="absolute inset-0 bg-black/40"
            onClick={() => setOpen(false)}
          />
          {/* w-72: room for the close button next to the title */}
          <aside className="absolute inset-y-0 left-0 w-72 max-w-[85vw] bg-surface shadow-xl">
            <button
              onClick={() => setOpen(false)}
              className="absolute right-3 top-5"
              aria-label="Close menu"
            >
              <Icon name="close" />
            </button>
            <Sidebar onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <main className="min-w-0 flex-1">
        {/* Keyed by path, so a page that failed does not stay failed after navigating away. */}
        <PageErrorBoundary key={pathname}>
          <Suspense fallback={<PageLoading />}>
            <Outlet />
          </Suspense>
        </PageErrorBoundary>
      </main>
    </div>
  );
}

export default Layout;
