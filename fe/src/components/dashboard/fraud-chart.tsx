"use client";

import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { formatBucketLabel } from "@/lib/format";
import type { Bucket } from "@/lib/stats";

const CHART_CONFIG = {
  legit: { label: "Legit", color: "var(--chart-1)" },
  fraud: { label: "Fraud", color: "var(--chart-2)" },
} satisfies ChartConfig;

export function FraudChart({ buckets }: { buckets: Bucket[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Predictions over time</CardTitle>
        <CardDescription>Legit vs fraud per time bucket (UTC)</CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={CHART_CONFIG} className="min-h-64 w-full">
          <BarChart data={buckets} accessibilityLayer>
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey="bucket"
              tickLine={false}
              axisLine={false}
              tickMargin={8}
              tickFormatter={formatBucketLabel}
            />
            <YAxis allowDecimals={false} tickLine={false} axisLine={false} width={32} />
            <ChartTooltip content={<ChartTooltipContent labelFormatter={(label) => formatBucketLabel(String(label))} />} />
            <ChartLegend content={<ChartLegendContent />} />
            <Bar dataKey="legit" stackId="a" fill="var(--color-legit)" />
            <Bar dataKey="fraud" stackId="a" fill="var(--color-fraud)" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ChartContainer>
      </CardContent>
    </Card>
  );
}
