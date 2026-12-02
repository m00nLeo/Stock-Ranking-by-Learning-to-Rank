"use client";

import { StatCardRow } from "@/components/dashboard/StatCardRow";
import { RankingPanel } from "@/components/RankingPanel";
import { useNgonNgu } from "@/components/shell/LanguageContext";

export default function RankingsPage() {
  const { t } = useNgonNgu();
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-fg">{t.rankingsPage.title}</h1>
        <p className="text-sm text-muted">{t.rankingsPage.subtitle}</p>
      </div>
      <StatCardRow />
      <RankingPanel />
    </div>
  );
}
