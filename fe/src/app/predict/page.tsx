import { BatchUpload } from "@/components/predict/batch-upload";
import { SingleForm } from "@/components/predict/single-form";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

export const metadata = { title: "Predict | FraudWatch" };

export default function PredictPage() {
  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Predict</h1>
        <p className="text-sm text-muted-foreground">
          Score one transaction or upload a CSV for batch scoring.
        </p>
      </div>
      <Tabs defaultValue="single">
        <TabsList>
          <TabsTrigger value="single">Single</TabsTrigger>
          <TabsTrigger value="batch">Batch (CSV)</TabsTrigger>
        </TabsList>
        <TabsContent value="single">
          <SingleForm />
        </TabsContent>
        <TabsContent value="batch">
          <BatchUpload />
        </TabsContent>
      </Tabs>
    </div>
  );
}
