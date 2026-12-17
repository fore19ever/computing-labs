# Recorded path preview

Place PathPreview.h in an Unreal Engine 5 C++ module that depends on Core and Engine.
In a development build, call this example from an actor's BeginPlay on the game thread
after including the header.

```cpp
const TArray<FVector> Track = {
    FVector(0, 0, 0), FVector(3, 4, 0), FVector(3, 4, 2)
};
const double Distance = PathPreview::Draw(GetWorld(), Track, GetActorLocation());
ensure(FMath::IsNearlyEqual(Distance, 7.0));
```

The first segment is level (yellow) and the second climbs two metres (cyan).
This example uses a local coordinate frame with a fixed heading. It has no
geodetic projection, remote connection or vehicle controller.
