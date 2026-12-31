import type { Results } from "./results";
import type { Session } from "./session";
import type { Store } from "./state";

export interface Ctx {
  store: Store;
  session: Session;
  results: Results | null;
}

export interface View {
  el: HTMLElement;
  /** Called after the analysis or the store changes, only while the view is visible. */
  update(): void;
}
