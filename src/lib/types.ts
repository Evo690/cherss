export interface Profile {
  rating: number;
  games: number;
  positions: number;
}

export interface SelfTestCase {
  fen: string;
  catSelf: number;
  catOppo: number;
  top: [string, number][];
  value: number;
}

export interface ModelMeta {
  version: number;
  username: string;
  baseModel: string;
  eloShift: number;
  profiles: Record<string, Profile>;
  defaultProfile: string;
  moves: string[];
  quantized: boolean;
  params: number;
  sizeBytes: number;
  exportedAt: string;
  training: {
    finetuned: boolean;
    trainPositions?: number;
    bestEpoch?: number;
    device?: string;
    trainSeconds?: number;
    valBase?: Record<string, number>;
    valFinetuned?: Record<string, number>;
  };
  selftest: SelfTestCase[];
}

export interface HeldoutGame {
  id: number;
  url: string;
  endTime: number;
  timeClass: string;
  timeControl: string;
  color: "white" | "black";
  result: string;
  playerResult: string;
  playerRating: number;
  opponent: { name: string; rating: number };
  plies: number;
  moves: string[];
}

export interface Candidate {
  uci: string;
  san: string;
  p: number;
}

export interface Thought {
  uci: string;
  san: string;
  candidates: Candidate[];
  winProb?: number; // side to move, model's value head
  source: "clone" | "stockfish" | "lite";
  ms: number;
  note?: string;
}

export interface GameReview {
  acpl: { white: number; black: number };
  counts: Record<"white" | "black", { inaccuracy: number; mistake: number; blunder: number; moves: number }>;
  losses: number[]; // centipawn loss per ply
}

export interface GameRecord {
  id: string;
  date: number;
  userColor: "white" | "black";
  result: "win" | "loss" | "draw";
  reason: string;
  plies: number;
  sans: string[];
  userRating: number;
  botLabel: string;
  engine: "clone" | "stockfish" | "lite";
  review?: GameReview;
}
