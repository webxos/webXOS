/**
 * Lightweight TypeScript helpers for the RATTLESNAKE HTML game.
 * Drop into the megalith page via <script type="module"> or a bundler.
 *
 * Does NOT include wallet-adapter — pass your own signAndSend function.
 */

export type Skin = {
  id: string;
  name: string;
  price_usdc: number;
  preview_css: string;
  rarity: string;
};

export type Player = {
  wallet: string;
  unlocked_skins: string[];
  high_score: number;
  total_paid_usdc: number;
};

export type PreparePurchase = {
  purchase_id: string;
  amount_usdc: number;
  treasury: string;
  usdc_mint: string;
  skin_id: string;
  message: string;
  serialized_tx?: string | null;
};

const defaultBase = () =>
  (typeof window !== "undefined" && (window as any).RATTLESNAKE_API) ||
  "http://localhost:8090";

export async function fetchSkins(apiBase = defaultBase()): Promise<Skin[]> {
  const res = await fetch(`${apiBase}/skins`);
  if (!res.ok) throw new Error("Failed to load skins");
  const data = await res.json();
  return data.skins as Skin[];
}

export async function fetchPlayer(
  wallet: string,
  apiBase = defaultBase()
): Promise<Player> {
  const res = await fetch(`${apiBase}/players/${wallet}`);
  if (!res.ok) throw new Error("Failed to load player");
  return res.json();
}

export async function preparePurchase(
  wallet: string,
  skinId: string,
  apiBase = defaultBase()
): Promise<PreparePurchase> {
  const res = await fetch(`${apiBase}/purchases/prepare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ wallet, skin_id: skinId }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function confirmPurchase(
  purchaseId: string,
  signature: string,
  wallet: string,
  apiBase = defaultBase()
): Promise<{ status: string; unlocked_skins?: string[]; error?: string }> {
  const res = await fetch(`${apiBase}/purchases/confirm`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      purchase_id: purchaseId,
      signature,
      wallet,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function submitScore(
  wallet: string,
  score: number,
  skinId = "default",
  apiBase = defaultBase()
): Promise<{ accepted: boolean; high_score: number; rank?: number }> {
  const res = await fetch(`${apiBase}/scores`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ wallet, score, skin_id: skinId }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchLeaderboard(
  limit = 20,
  apiBase = defaultBase()
): Promise<{ rank: number; wallet: string; score: number; skin_id: string }[]> {
  const res = await fetch(`${apiBase}/leaderboard?limit=${limit}`);
  if (!res.ok) throw new Error("Failed to load leaderboard");
  const data = await res.json();
  return data.entries;
}

/**
 * Full buy flow when you already have a function that sends USDC and returns a signature.
 *
 * example:
 *   await buySkinFlow(wallet, "rattle_gold", async (prep) => {
 *     // build + sign SPL transfer of prep.amount_usdc to prep.treasury
 *     return signature;
 *   });
 */
export async function buySkinFlow(
  wallet: string,
  skinId: string,
  signAndSend: (prep: PreparePurchase) => Promise<string>,
  apiBase = defaultBase()
) {
  const prep = await preparePurchase(wallet, skinId, apiBase);
  if (prep.amount_usdc <= 0) {
    return confirmPurchase(prep.purchase_id, "FREE", wallet, apiBase);
  }
  const sig = await signAndSend(prep);
  return confirmPurchase(prep.purchase_id, sig, wallet, apiBase);
}
