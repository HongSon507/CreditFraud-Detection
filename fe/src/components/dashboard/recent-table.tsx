import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatAmount, formatDateTime, formatPercent } from "@/lib/format";
import type { HistoryRecord } from "@/lib/types";

const RECENT_LIMIT = 20;

export function ResultBadge({ isFraud }: { isFraud: boolean }) {
  return isFraud ? (
    <Badge className="bg-fraud/15 text-fraud">Fraud</Badge>
  ) : (
    <Badge className="bg-legit/15 text-legit">Legit</Badge>
  );
}

export function RecentTable({ records }: { records: HistoryRecord[] }) {
  const recent = records.slice(0, RECENT_LIMIT);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Recent predictions</CardTitle>
        <CardDescription>Latest {RECENT_LIMIT} scored transactions</CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Time</TableHead>
              <TableHead>Source</TableHead>
              <TableHead className="text-right">Amount</TableHead>
              <TableHead className="text-right">Probability</TableHead>
              <TableHead>Result</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {recent.map((record) => (
              <TableRow key={record.id}>
                <TableCell>{formatDateTime(record.ts)}</TableCell>
                <TableCell className="capitalize">{record.source}</TableCell>
                <TableCell className="text-right tabular-nums">{formatAmount(record.amount)}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {formatPercent(record.probability)}
                </TableCell>
                <TableCell>
                  <ResultBadge isFraud={record.isFraud} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}
