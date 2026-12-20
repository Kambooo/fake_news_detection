import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import { ConfirmDialog, Modal } from "../components/Modal";
import { Skeleton } from "../components/Skeleton";
import Verdict from "../components/Verdict";
import {
  apiErrorMessage,
  formatDateTime,
  formatMs,
  formatProbability,
  MODEL_LABELS,
  STYLE_SCORE_LABEL,
  styleProbability,
} from "../format";
import { useToast } from "../toast/ToastContext";

const PAGE_SIZES = [10, 20, 50, 100];
const SEARCH_DELAY_MS = 300;
const EMPTY_FILTERS = { prediction: "", model: "", source: "" };

function SourceBadge({ source }) {
  return source === "compare" ? (
    <span className="rounded bg-surface-2 px-2 py-0.5 text-xs text-ink-2">Comparison</span>
  ) : (
    <span className="text-xs text-ink-2">Single</span>
  );
}

function Select({ label, value, onChange, children }) {
  return (
    <label className="text-sm muted">
      {label}
      <select className="field mt-1 block" value={value} onChange={(e) => onChange(e.target.value)}>
        {children}
      </select>
    </label>
  );
}

function DetailModal({ id, onClose, onDelete }) {
  const [state, setState] = useState({ id: null });

  useEffect(() => {
    API.get(`/history/${id}`)
      .then((r) => setState({ id, item: r.data }))
      .catch((err) => setState({ id, error: apiErrorMessage(err, "Could not load this prediction.") }));
  }, [id]);

  const item = state.id === id ? state.item : null;
  const error = state.id === id ? state.error : null;

  return (
    <Modal
      title="Prediction details"
      onClose={onClose}
      size="max-w-3xl"
      footer={
        <>
          <button className="btn-secondary" onClick={onClose}>
            Close
          </button>
          {item && (
            <button className="btn-danger" onClick={() => onDelete(item)}>
              Delete
            </button>
          )}
        </>
      }
    >
      {error ? (
        <p className="notice">{error}</p>
      ) : !item ? (
        <div className="space-y-3">
          <Skeleton className="h-6 w-32" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-5/6" />
        </div>
      ) : (
        <>
          <dl className="mb-6 grid grid-cols-2 gap-4 sm:grid-cols-3">
            <div>
              <dt className="text-sm muted">Verdict</dt>
              <dd className="mt-1">
                <Verdict value={item.prediction} />
              </dd>
            </div>
            <div>
              <dt className="text-sm muted">{STYLE_SCORE_LABEL}</dt>
              <dd className="mt-1 font-semibold tabular-nums">{formatProbability(styleProbability(item))}</dd>
            </div>
            <div>
              <dt className="text-sm muted">Model</dt>
              <dd className="mt-1">{MODEL_LABELS[item.model] ?? item.model ?? "–"}</dd>
            </div>
            <div>
              <dt className="text-sm muted">Processing time</dt>
              <dd className="mt-1 tabular-nums">{formatMs(item.processing_ms)}</dd>
            </div>
            <div>
              <dt className="text-sm muted">Source</dt>
              <dd className="mt-1">
                <SourceBadge source={item.source} />
              </dd>
            </div>
            <div>
              <dt className="text-sm muted">Date</dt>
              <dd className="mt-1">{formatDateTime(item.created_at)}</dd>
            </div>
          </dl>
          <h3 className="mb-2 text-sm font-semibold muted">
            Article ({item.article_length.toLocaleString()} characters)
          </h3>
          <p className="whitespace-pre-wrap rounded-lg bg-surface-2 p-4 text-sm leading-relaxed">
            {item.article}
          </p>
        </>
      )}
    </Modal>
  );
}

function History() {
  const toast = useToast();

  const [search, setSearch] = useState("");
  const [query, setQuery] = useState(""); // debounced search
  const [filters, setFilters] = useState(EMPTY_FILTERS);
  const [sort, setSort] = useState("newest");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [reload, setReload] = useState(0);
  const [response, setResponse] = useState(null); // { key, data } | { key, error }

  const [detailId, setDetailId] = useState(null);
  const [pendingDelete, setPendingDelete] = useState(null); // item | "all"
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      setQuery(search.trim());
      setPage(1);
    }, SEARCH_DELAY_MS);
    return () => clearTimeout(timer);
  }, [search]);

  const params = useMemo(() => {
    const p = { page, page_size: pageSize, sort };
    if (query) p.q = query;
    for (const [name, value] of Object.entries(filters)) if (value) p[name] = value;
    return p;
  }, [page, pageSize, sort, query, filters]);

  const key = JSON.stringify(params) + reload;

  useEffect(() => {
    API.get("/history", { params })
      .then((r) => setResponse({ key, data: r.data }))
      .catch((err) =>
        setResponse({ key, error: apiErrorMessage(err, "Could not load history. Is the backend running?") }),
      );
  }, [key, params]);

  const loading = !response || response.key !== key;
  const data = response?.data;
  const filtered = Boolean(query) || Object.values(filters).some(Boolean);

  const setFilter = (name) => (value) => {
    setFilters((f) => ({ ...f, [name]: value }));
    setPage(1);
  };

  const resetFilters = () => {
    setSearch("");
    setQuery("");
    setFilters(EMPTY_FILTERS);
    setPage(1);
  };

  const confirmDelete = async () => {
    setBusy(true);
    try {
      if (pendingDelete === "all") {
        const r = await API.delete("/history");
        toast.success(`Deleted ${r.data.deleted.toLocaleString()} predictions.`);
        setPage(1);
      } else {
        await API.delete(`/history/${pendingDelete.id}`);
        toast.success("Prediction deleted.");
        // Step back if this was the last row on the last page.
        if (data?.items.length === 1 && page > 1) setPage(page - 1);
      }
      setDetailId(null);
      setReload((n) => n + 1);
    } catch (err) {
      toast.error(apiErrorMessage(err, "Could not delete."));
    } finally {
      setBusy(false);
      setPendingDelete(null);
    }
  };

  const first = data ? (data.page - 1) * data.page_size + 1 : 0;
  const last = data ? first + data.items.length - 1 : 0;

  return (
    <div className="page">
      <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="page-title">Prediction history</h1>
          <p className="muted">Every saved prediction. Dates are shown in your local time.</p>
        </div>
        {data?.total > 0 && !filtered && (
          <button onClick={() => setPendingDelete("all")} className="btn-danger">
            Clear history
          </button>
        )}
      </div>

      {/* Filters: one row above the table */}
      <div className="card mb-4 flex flex-wrap items-end gap-3 p-4">
        <label className="min-w-56 flex-1 text-sm muted">
          Search article text
          <input
            type="search"
            className="field mt-1 block w-full"
            placeholder="e.g. election"
            value={search}
            maxLength={200}
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
        <Select label="Verdict" value={filters.prediction} onChange={setFilter("prediction")}>
          <option value="">All</option>
          <option value="FAKE">FAKE</option>
          <option value="REAL">REAL</option>
        </Select>
        <Select label="Model" value={filters.model} onChange={setFilter("model")}>
          <option value="">All models</option>
          {Object.entries(MODEL_LABELS).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </Select>
        <Select label="Source" value={filters.source} onChange={setFilter("source")}>
          <option value="">All</option>
          <option value="predict">Single prediction</option>
          <option value="compare">Comparison</option>
        </Select>
        <Select
          label="Sort"
          value={sort}
          onChange={(value) => {
            setSort(value);
            setPage(1);
          }}
        >
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
        </Select>
        {filtered && (
          <button className="btn-secondary mb-0.5" onClick={resetFilters}>
            Clear filters
          </button>
        )}
      </div>

      {response?.error && response.key === key ? (
        <p className="notice whitespace-pre-line">{response.error}</p>
      ) : !data ? (
        <div className="card space-y-4" role="status" aria-label="Loading">
          {Array.from({ length: 6 }, (_, i) => (
            <Skeleton key={i} className="h-6 w-full" />
          ))}
        </div>
      ) : data.total === 0 ? (
        <div className="card text-center">
          {filtered ? (
            <>
              <p className="muted">No predictions match these filters.</p>
              <button className="btn-secondary mt-3" onClick={resetFilters}>
                Clear filters
              </button>
            </>
          ) : (
            <p className="muted">
              No predictions yet.{" "}
              <Link to="/" className="text-accent hover:underline">
                Analyze an article
              </Link>{" "}
              to get started.
            </p>
          )}
        </div>
      ) : (
        <div className={`transition-opacity ${loading ? "opacity-60" : ""}`}>
          {/* relative: keeps the absolutely positioned sr-only "Actions" header inside this
              scroll container (otherwise it widens the page on phones) */}
          <div className="card relative overflow-x-auto p-0">
            <table className="w-full text-sm">
              <thead className="table-head">
                <tr>
                  <th className="p-3">Article</th>
                  <th className="p-3">Verdict</th>
                  <th className="p-3">Model</th>
                  <th className="p-3">Source</th>
                  <th className="p-3 text-right">{STYLE_SCORE_LABEL}</th>
                  <th className="p-3 text-right">Time</th>
                  <th className="p-3">Date</th>
                  <th className="p-3">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.id} className="border-t border-line hover:bg-surface-2">
                    <td className="w-full min-w-40 max-w-0 p-3">
                      <button
                        className="block w-full truncate text-left hover:text-accent"
                        title="Show full article"
                        onClick={() => setDetailId(item.id)}
                      >
                        {item.preview}
                      </button>
                    </td>
                    <td className="p-3">
                      <Verdict value={item.prediction} />
                    </td>
                    <td className="whitespace-nowrap p-3 muted">
                      {MODEL_LABELS[item.model] ?? item.model ?? "–"}
                    </td>
                    <td className="whitespace-nowrap p-3">
                      <SourceBadge source={item.source} />
                    </td>
                    <td className="p-3 text-right tabular-nums">{formatProbability(styleProbability(item))}</td>
                    <td className="whitespace-nowrap p-3 text-right tabular-nums muted">
                      {formatMs(item.processing_ms)}
                    </td>
                    <td className="whitespace-nowrap p-3 muted">{formatDateTime(item.created_at, true)}</td>
                    <td className="whitespace-nowrap p-3 text-right">
                      <button
                        className="mr-3 font-medium text-accent hover:underline"
                        onClick={() => setDetailId(item.id)}
                        aria-label={`View prediction ${item.id}`}
                      >
                        View
                      </button>
                      <button
                        className="font-medium text-red-700 hover:underline dark:text-red-400"
                        onClick={() => setPendingDelete(item)}
                        aria-label={`Delete prediction ${item.id}`}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <nav
            className="mt-4 flex flex-wrap items-center justify-between gap-3 text-sm"
            aria-label="Pagination"
          >
            <p className="muted">
              Showing {first.toLocaleString()}–{last.toLocaleString()} of {data.total.toLocaleString()}
            </p>
            <div className="flex items-center gap-2">
              <label className="muted">
                Per page{" "}
                <select
                  className="field ml-1 py-1"
                  value={pageSize}
                  onChange={(e) => {
                    setPageSize(Number(e.target.value));
                    setPage(1);
                  }}
                >
                  {PAGE_SIZES.map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
              <button className="btn-secondary" disabled={page <= 1} onClick={() => setPage(page - 1)}>
                Previous
              </button>
              <span className="tabular-nums">
                Page {data.page} of {data.pages}
              </span>
              <button
                className="btn-secondary"
                disabled={page >= data.pages}
                onClick={() => setPage(page + 1)}
              >
                Next
              </button>
            </div>
          </nav>
        </div>
      )}

      {detailId != null && (
        <DetailModal id={detailId} onClose={() => setDetailId(null)} onDelete={setPendingDelete} />
      )}

      {pendingDelete && (
        <ConfirmDialog
          title={pendingDelete === "all" ? "Clear all history?" : "Delete this prediction?"}
          message={
            pendingDelete === "all"
              ? `This permanently deletes all ${data?.total.toLocaleString()} saved predictions.`
              : "This permanently deletes the saved prediction."
          }
          confirmLabel={pendingDelete === "all" ? "Delete all" : "Delete"}
          busy={busy}
          onConfirm={confirmDelete}
          onCancel={() => setPendingDelete(null)}
        />
      )}
    </div>
  );
}

export default History;
