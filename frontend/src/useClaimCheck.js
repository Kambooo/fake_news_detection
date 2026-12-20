import { useEffect, useRef, useState } from "react";

import API from "./api";
import { apiErrorMessage } from "./format";

const IDLE = { result: null, error: "", loading: false };

/**
 * Runs POST /verify-claims when asked (never on its own: it sends parts of the
 * article to Wikipedia) and counts the seconds while it runs, since a first
 * check can take over a minute. A reset or a newer run discards the answer of
 * an older one.
 */
export function useClaimCheck() {
  const [state, setState] = useState(IDLE);
  const [elapsed, setElapsed] = useState(0);
  const latest = useRef(0);

  useEffect(() => {
    if (!state.loading) return undefined;
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [state.loading]);

  const run = async (text) => {
    const id = ++latest.current;
    setElapsed(0);
    setState({ result: null, error: "", loading: true });
    try {
      const response = await API.post("/verify-claims", { text });
      if (id === latest.current) setState({ result: response.data, error: "", loading: false });
    } catch (err) {
      console.error(err);
      if (id === latest.current) {
        setState({
          result: null,
          error: apiErrorMessage(err, "The claim check failed. Is the backend running?"),
          loading: false,
        });
      }
    }
  };

  /** Show a saved check (GET /claim-checks/{id}) as if it had just run. */
  const show = (result) => {
    latest.current += 1;
    setState({ result, error: "", loading: false });
  };

  const reset = () => {
    latest.current += 1;
    setState(IDLE);
  };

  return { ...state, elapsed, run, show, reset };
}
