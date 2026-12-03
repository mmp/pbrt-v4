// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#include <pbrt/util/memory.h>
#include <pbrt/wavefront/workitems.h>

using namespace pbrt;

// A ray that misses while it is inside a medium goes into the medium sample queue
// with the state of its path, including the depth that the medium sampling kernel
// uses to decide whether to terminate and to number the sample dimensions.
TEST(MediumSampleQueue, PushRayWorkItemKeepsFields) {
    Allocator alloc;
    MediumSampleQueue queue(4, alloc);

    // Fill the slot with something else, so that a field that Push() does not set
    // cannot pass by accident.
    for (int i = 0; i < 4; ++i) {
        queue.depth[i] = -12345;
        queue.pixelIndex[i] = -12345;
        queue.specularBounce[i] = -12345;
        queue.anyNonSpecularBounces[i] = -12345;
        queue.tMax[i] = -1;
        queue.etaScale[i] = -1;
    }

    // Distinct values everywhere, in particular for the fields of the same type.
    RayWorkItem r{};
    r.ray = Ray(Point3f(1, 2, 3), Vector3f(4, 5, 6));
    r.depth = 7;
    r.pixelIndex = 3;
    r.beta = SampledSpectrum(0.25f);
    r.r_u = SampledSpectrum(0.5f);
    r.r_l = SampledSpectrum(0.75f);
    r.etaScale = 1.5f;
    r.specularBounce = 1;
    r.anyNonSpecularBounces = 2;
    int index = queue.Push(r, 2.5f);

    const MediumSampleWorkItem w = queue[index];
    EXPECT_EQ(r.ray.o, w.ray.o);
    EXPECT_EQ(r.ray.d, w.ray.d);
    EXPECT_EQ(7, w.depth);
    EXPECT_EQ(3, w.pixelIndex);
    EXPECT_EQ(2.5f, w.tMax);
    EXPECT_EQ(0.25f, w.beta[0]);
    EXPECT_EQ(0.5f, w.r_u[0]);
    EXPECT_EQ(0.75f, w.r_l[0]);
    EXPECT_EQ(1.5f, w.etaScale);
    EXPECT_EQ(1, w.specularBounce);
    EXPECT_EQ(2, w.anyNonSpecularBounces);
}
