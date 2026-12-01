/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/

#include "itkImageIOBase.h"
#include "itkGTest.h"

namespace
{
// Minimal image IO to test image information processing of ImageIOBase
class TestImageIO : public itk::ImageIOBase
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(TestImageIO);
  using Self = TestImageIO;
  using Superclass = itk::ImageIOBase;
  using Pointer = itk::SmartPointer<Self>;
  itkNewMacro(Self);
  itkOverrideGetNameOfClassMacro(TestImageIO);

  bool
  CanReadFile(const char *) override
  {
    return false;
  }
  void
  ReadImageInformation() override
  {}
  void
  Read(void *) override
  {}
  bool
  CanWriteFile(const char *) override
  {
    return false;
  }
  void
  WriteImageInformation() override
  {}
  void
  Write(const void *) override
  {}

protected:
  TestImageIO() = default;
  ~TestImageIO() override = default;
};

// Create an image IO with image information of an image with the specified dimension,
// with sizes 2, 3, 4, ..., spacing 0.5, -1.5, 2.5, ..., origin 10, 20, 30, ...,
// and direction axes permuted by 1 (axis i is along physical axis i+1).
TestImageIO::Pointer
MakeImageIO(unsigned int dimension)
{
  auto imageIO = TestImageIO::New();
  imageIO->SetNumberOfDimensions(dimension);
  for (unsigned int i = 0; i < dimension; ++i)
  {
    imageIO->SetDimensions(i, i + 2);
    imageIO->SetSpacing(i, (i % 2 ? -1.0 : 1.0) * (i + 0.5));
    imageIO->SetOrigin(i, 10.0 * (i + 1));
    std::vector<double> axis(dimension, 0.0);
    axis[(i + 1) % dimension] = 1.0;
    imageIO->SetDirection(i, axis);
  }
  return imageIO;
}
} // namespace

TEST(ImageIOBase, ComputeImageGeometrySameDimension)
{
  auto imageIO = MakeImageIO(3);

  std::vector<itk::SizeValueType> size;
  std::vector<double>             spacing;
  std::vector<double>             origin;
  vnl_matrix<double>              direction;
  imageIO->ComputeImageGeometry(3, size, spacing, origin, direction);

  EXPECT_EQ(size, (std::vector<itk::SizeValueType>{ 2, 3, 4 }));
  EXPECT_EQ(spacing, (std::vector<double>{ 0.5, -1.5, 2.5 }));
  EXPECT_EQ(origin, (std::vector<double>{ 10.0, 20.0, 30.0 }));
  // Axis directions are stored in columns
  vnl_matrix<double> expectedDirection(3, 3, 0.0);
  expectedDirection[1][0] = 1.0;
  expectedDirection[2][1] = 1.0;
  expectedDirection[0][2] = 1.0;
  EXPECT_EQ(direction, expectedDirection);

  itk::ImageIOBase::FlipAxesWithNegativeSpacing(spacing, direction);
  EXPECT_EQ(spacing, (std::vector<double>{ 0.5, 1.5, 2.5 }));
  expectedDirection[2][1] = -1.0;
  EXPECT_EQ(direction, expectedDirection);
}

TEST(ImageIOBase, ComputeImageGeometryLargerImageDimension)
{
  // Missing dimensions get size 1, spacing 1, origin 0, and identity direction
  auto imageIO = MakeImageIO(2);

  std::vector<itk::SizeValueType> size;
  std::vector<double>             spacing;
  std::vector<double>             origin;
  vnl_matrix<double>              direction;
  imageIO->ComputeImageGeometry(3, size, spacing, origin, direction);

  EXPECT_EQ(size, (std::vector<itk::SizeValueType>{ 2, 3, 1 }));
  EXPECT_EQ(spacing, (std::vector<double>{ 0.5, -1.5, 1.0 }));
  EXPECT_EQ(origin, (std::vector<double>{ 10.0, 20.0, 0.0 }));
  vnl_matrix<double> expectedDirection(3, 3, 0.0);
  expectedDirection[1][0] = 1.0;
  expectedDirection[0][1] = 1.0;
  expectedDirection[2][2] = 1.0;
  EXPECT_EQ(direction, expectedDirection);
}

TEST(ImageIOBase, ComputeImageGeometrySmallerImageDimension)
{
  // Extra dimensions are dropped and default direction is used
  auto imageIO = MakeImageIO(4);

  std::vector<itk::SizeValueType> size;
  std::vector<double>             spacing;
  std::vector<double>             origin;
  vnl_matrix<double>              direction;
  imageIO->ComputeImageGeometry(3, size, spacing, origin, direction);

  EXPECT_EQ(size, (std::vector<itk::SizeValueType>{ 2, 3, 4 }));
  EXPECT_EQ(spacing, (std::vector<double>{ 0.5, -1.5, 2.5 }));
  EXPECT_EQ(origin, (std::vector<double>{ 10.0, 20.0, 30.0 }));
  vnl_matrix<double> expectedDirection(3, 3);
  expectedDirection.set_identity();
  EXPECT_EQ(direction, expectedDirection);
}

TEST(ImageIOBase, FlipAxesWithNegativeSpacingMismatchingSize)
{
  std::vector<double> spacing{ 1.0, -1.0 };
  vnl_matrix<double>  direction(3, 3);
  direction.set_identity();
  EXPECT_THROW(itk::ImageIOBase::FlipAxesWithNegativeSpacing(spacing, direction), itk::ExceptionObject);
}
