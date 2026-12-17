#pragma once
#include "CoreMinimal.h"
#include "DrawDebugHelpers.h"
#include "Engine/World.h"

// UE5 debug overlay for a recorded route in local east/north/up metres.
namespace PathPreview
{
    inline FVector ToWorld(FVector Point, FVector Origin)
    {
        // North is +X, east is +Y, world units are centimetres.
        return Origin + FVector(Point.Y, Point.X, Point.Z) * 100.0;
    }

    inline double Draw(UWorld* World, const TArray<FVector>& Samples,
                       FVector Origin, float Lifetime = 5.f)
    {
        if (!World || Samples.Num() < 2) return 0.0;
        double LengthMetres = 0.0;
        FVector Previous = ToWorld(Samples[0], Origin);
        for (int32 Index = 1; Index < Samples.Num(); ++Index)
        {
            const FVector Next = ToWorld(Samples[Index], Origin);
            const double Distance = FVector::Dist(Previous, Next);
            if (Distance < 0.01) continue;
            const FColor Color = Next.Z > Previous.Z ? FColor::Cyan : FColor::Yellow;
            DrawDebugLine(World, Previous, Next, Color, false, Lifetime, 0, 2.f);
            LengthMetres += Distance / 100.0;
            Previous = Next;
        }
        return LengthMetres;
    }
}
