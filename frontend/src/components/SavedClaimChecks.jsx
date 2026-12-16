import { useEffect, useState } from "react";

import API from "../api";
import { apiErrorMessage, formatDateTime } from "../format";
import { useToast } from "../toast/ToastContext";
import { ConfirmDialog } from "./Modal";
import { Skeleton } from "./Skeleton";

const PAGE_SIZE = 10;

/**
 * The newest saved claim checks (GET /claim-checks), each of which can be
 * opened again (GET /claim-checks/{id}; onOpen gets the full check) or deleted
 * (onDeleted gets its id). Reloads when latestId, the id of a check that has
 * just been saved, changes.
 */
function SavedClaimChecks({ latestId, onOpen, onDeleted }) {
  const toast = useToast();
  const [reload, setReload] = useState(0);
  const [response, setResponse] = useState(null); // { key, data } | { key, error }
  const [pendingDelete, setPendingDelete] = useState(null);
  const [busy, setBusy] = useState(false);

  const key = `${latestId ?? ""}:${reload}`;

  useEffect(() => {
    API.get("/claim-checks", { params: { page_size: PAGE_SIZE } })
      .then((r) => setResponse({ key, data: r.data }))
      .catch((err) =>
        setResponse({ key, error: apiErrorMessage(err, "Could not load the saved claim checks.") }),
      );
  }, [key]);

  const open = async (id) => {
    try {
      const r = await API.get(`/claim-checks/${id}`);
      onOpen(r.data);
    } catch (err) {
      toast.error(apiErrorMessage(err, "Could not open the claim check."));
    }
  };

  const confirmDelete = async () => {
    const { id } = pendingDelete;
    setBusy(true);
    try {
      await API.delete(`/claim-checks/${id}`);
      toast.success("Claim check deleted.");
      onDeleted?.(id);
      setReload((n) => n + 1);
    } catch (err) {
      toast.error(apiErrorMessage(err, "Could not delete."));
    } finally {
      setBusy(false);
      setPendingDelete(null);
    }
  };

  const data = response?.data;

  return (
    <section className="card mt-6" aria-labelledby="saved-checks-title">
      <h2 id="saved-checks-title" className="text-lg font-semibold">
        Saved claim checks
      </h2>

      {response?.error ? (
        <p className="notice mt-3">{response.error}</p>
      ) : !data ? (
        <div className="mt-3 space-y-2">
          <Skeleton className="h-5 w-full" />
          <Skeleton className="h-5 w-4/5" />
        </div>
      ) : data.items.length === 0 ? (
        <p className="mt-3 text-sm muted">No saved claim checks yet.</p>
      ) : (
        <ul className="mt-3 divide-y divide-line">
          {data.items.map((item) => (
            <li key={item.id} className="py-3">
              <div className="flex items-baseline gap-4">
                <p className="min-w-0 flex-1 truncate" title={item.preview}>
                  {item.preview}
                </p>
                <span className="shrink-0 text-sm muted">{formatDateTime(item.created_at, true)}</span>
              </div>
              <div className="mt-1 flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
                <span className="text-sm tabular-nums muted">
                  {item.supported} supported · {item.contradicted} contradicted ·{" "}
                  {item.not_enough_evidence} not enough evidence
                </span>
                <span className="whitespace-nowrap">
                  <button
                    className="mr-3 font-medium text-accent hover:underline"
                    onClick={() => open(item.id)}
                    aria-label={`Open claim check ${item.id}`}
                  >
                    Open
                  </button>
                  <button
                    className="font-medium text-ink-2 hover:underline"
                    onClick={() => setPendingDelete(item)}
                    aria-label={`Delete claim check ${item.id}`}
                  >
                    Delete
                  </button>
                </span>
              </div>
            </li>
          ))}
        </ul>
      )}

      {data && data.total > data.items.length && (
        <p className="mt-2 text-xs muted">
          The newest {data.items.length} of {data.total.toLocaleString()}.
        </p>
      )}

      {pendingDelete && (
        <ConfirmDialog
          title="Delete this claim check?"
          message="This permanently deletes the saved claim check and its article."
          busy={busy}
          onConfirm={confirmDelete}
          onCancel={() => setPendingDelete(null)}
        />
      )}
    </section>
  );
}

export default SavedClaimChecks;
