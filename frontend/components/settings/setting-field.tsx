"use client";

import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";

export interface FieldSpec {
  key: string;
  label: string;
  help: string;
  min: number;
  max: number;
  step: number;
  unit?: string;
}

/** A slider and a number input bound to the same value. */
export function SettingField({
  spec,
  value,
  defaultValue,
  error,
  onChange,
}: {
  spec: FieldSpec;
  value: number;
  defaultValue: number;
  error?: string;
  onChange: (value: number) => void;
}) {
  const id = `setting-${spec.key}`;
  return (
    <div className="space-y-3">
      <div className="flex items-start justify-between gap-4">
        <div className="space-y-1">
          <Label htmlFor={id}>{spec.label}</Label>
          <p className="text-xs leading-relaxed text-muted-foreground">{spec.help}</p>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <Input
            id={id}
            type="number"
            inputMode="decimal"
            min={spec.min}
            max={spec.max}
            step={spec.step}
            value={Number.isNaN(value) ? "" : value}
            onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))}
            className="w-24 text-right tabular-nums"
            aria-invalid={!!error}
          />
          {/* Always reserve the unit column, so inputs line up even for unit-less fields. */}
          <span className="w-12 text-xs text-muted-foreground">{spec.unit}</span>
        </div>
      </div>
      <Slider
        min={spec.min}
        max={spec.max}
        step={spec.step}
        value={[Number.isNaN(value) ? spec.min : value]}
        onValueChange={([v]) => onChange(v)}
        aria-label={spec.label}
      />
      <div className="flex justify-between text-xs text-muted-foreground">
        <span>{error ? <span className="text-destructive">{error}</span> : `Default: ${defaultValue}`}</span>
        <span className="tabular-nums">{spec.min}–{spec.max}</span>
      </div>
    </div>
  );
}
