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

#include "itkExtractImageFilter.h"
#include "itkImage.h"
#include "itkGTest.h"

namespace
{
using StrategyEnum = itk::ExtractImageFilterEnums::DirectionCollapseStrategy;

// Rotation around the first axis, embedded in a 4x4 matrix
// with the last axis (time) mixed into the second axis.
vnl_matrix<double>
MakeInputDirection()
{
  vnl_matrix<double> direction(4, 4);
  direction.set_identity();
  const double c = std::cos(0.3);
  const double s = std::sin(0.3);
  direction[1][1] = c;
  direction[1][2] = -s;
  direction[2][1] = s;
  direction[2][2] = c;
  return direction;
}

void
ExpectMatrixNear(const vnl_matrix<double> & actual, const vnl_matrix<double> & expected)
{
  ASSERT_EQ(actual.rows(), expected.rows());
  ASSERT_EQ(actual.cols(), expected.cols());
  for (unsigned int r = 0; r < expected.rows(); ++r)
  {
    for (unsigned int c = 0; c < expected.cols(); ++c)
    {
      EXPECT_NEAR(actual[r][c], expected[r][c], 1e-12) << "at row " << r << " column " << c;
    }
  }
}
} // namespace

TEST(ExtractImageFilter, ComputeExtractedImageGeometryDropAxisSubmatrix)
{
  const std::vector<double> inputSpacing{ 1.0, 2.0, 3.0, 4.0 };
  const std::vector<double> inputOrigin{ 10.0, 20.0, 30.0, 40.0 };
  const vnl_matrix<double>  inputDirection = MakeInputDirection();

  // Remove the first axis: the rotation is kept in the output.
  std::vector<double> spacing;
  std::vector<double> origin;
  vnl_matrix<double>  direction;
  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     { false, true, true, true },
                                     3,
                                     StrategyEnum::DIRECTIONCOLLAPSETOSUBMATRIX,
                                     spacing,
                                     origin,
                                     direction);
  EXPECT_EQ(spacing, (std::vector<double>{ 2.0, 3.0, 4.0 }));
  EXPECT_EQ(origin, (std::vector<double>{ 20.0, 30.0, 40.0 }));
  vnl_matrix<double> expectedDirection = inputDirection.extract(3, 3, 1, 1);
  ExpectMatrixNear(direction, expectedDirection);

  // Remove the last axis (typical for extracting a 3D frame from a 4D image)
  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     { true, true, true, false },
                                     3,
                                     StrategyEnum::DIRECTIONCOLLAPSETOSUBMATRIX,
                                     spacing,
                                     origin,
                                     direction);
  EXPECT_EQ(spacing, (std::vector<double>{ 1.0, 2.0, 3.0 }));
  EXPECT_EQ(origin, (std::vector<double>{ 10.0, 20.0, 30.0 }));
  ExpectMatrixNear(direction, inputDirection.extract(3, 3, 0, 0));
}

TEST(ExtractImageFilter, ComputeExtractedImageGeometrySingularSubmatrix)
{
  const std::vector<double> inputSpacing{ 1.0, 2.0, 3.0 };
  const std::vector<double> inputOrigin{ 10.0, 20.0, 30.0 };
  // First two axes are swapped and the third axis is kept, therefore removing
  // the first axis gives a singular 2x2 submatrix.
  vnl_matrix<double> inputDirection(3, 3, 0.0);
  inputDirection[0][1] = 1.0;
  inputDirection[1][0] = 1.0;
  inputDirection[2][2] = 1.0;
  const std::vector<bool> keptAxes{ false, true, true };

  std::vector<double> spacing;
  std::vector<double> origin;
  vnl_matrix<double>  direction;
  EXPECT_THROW(itk::ComputeExtractedImageGeometry(inputSpacing,
                                                  inputOrigin,
                                                  inputDirection,
                                                  keptAxes,
                                                  2,
                                                  StrategyEnum::DIRECTIONCOLLAPSETOSUBMATRIX,
                                                  spacing,
                                                  origin,
                                                  direction),
               itk::ExceptionObject);

  vnl_matrix<double> identity(2, 2);
  identity.set_identity();
  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     keptAxes,
                                     2,
                                     StrategyEnum::DIRECTIONCOLLAPSETOGUESS,
                                     spacing,
                                     origin,
                                     direction);
  ExpectMatrixNear(direction, identity);
  EXPECT_EQ(spacing, (std::vector<double>{ 2.0, 3.0 }));
  EXPECT_EQ(origin, (std::vector<double>{ 20.0, 30.0 }));

  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     keptAxes,
                                     2,
                                     StrategyEnum::DIRECTIONCOLLAPSETOIDENTITY,
                                     spacing,
                                     origin,
                                     direction);
  ExpectMatrixNear(direction, identity);

  EXPECT_THROW(itk::ComputeExtractedImageGeometry(inputSpacing,
                                                  inputOrigin,
                                                  inputDirection,
                                                  keptAxes,
                                                  2,
                                                  StrategyEnum::DIRECTIONCOLLAPSETOUNKOWN,
                                                  spacing,
                                                  origin,
                                                  direction),
               itk::ExceptionObject);
}

TEST(ExtractImageFilter, ComputeExtractedImageGeometrySameDimension)
{
  const std::vector<double> inputSpacing{ 1.0, 2.0, 3.0 };
  const std::vector<double> inputOrigin{ 10.0, 20.0, 30.0 };
  vnl_matrix<double>        inputDirection = MakeInputDirection().extract(3, 3, 0, 0);

  // Strategy is not needed if the dimension does not change
  std::vector<double> spacing;
  std::vector<double> origin;
  vnl_matrix<double>  direction;
  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     { true, true, true },
                                     3,
                                     StrategyEnum::DIRECTIONCOLLAPSETOUNKOWN,
                                     spacing,
                                     origin,
                                     direction);
  EXPECT_EQ(spacing, inputSpacing);
  EXPECT_EQ(origin, inputOrigin);
  ExpectMatrixNear(direction, inputDirection);
}

TEST(ExtractImageFilter, ComputeExtractedImageGeometryIncreaseDimension)
{
  const std::vector<double> inputSpacing{ 2.0, 3.0 };
  const std::vector<double> inputOrigin{ 20.0, 30.0 };
  vnl_matrix<double>        inputDirection(2, 2);
  inputDirection[0][0] = 0.0;
  inputDirection[0][1] = -1.0;
  inputDirection[1][0] = 1.0;
  inputDirection[1][1] = 0.0;

  std::vector<double> spacing;
  std::vector<double> origin;
  vnl_matrix<double>  direction;
  itk::ComputeExtractedImageGeometry(inputSpacing,
                                     inputOrigin,
                                     inputDirection,
                                     {},
                                     3,
                                     StrategyEnum::DIRECTIONCOLLAPSETOSUBMATRIX,
                                     spacing,
                                     origin,
                                     direction);
  EXPECT_EQ(spacing, (std::vector<double>{ 2.0, 3.0, 1.0 }));
  EXPECT_EQ(origin, (std::vector<double>{ 20.0, 30.0, 0.0 }));
  vnl_matrix<double> expectedDirection(3, 3, 0.0);
  expectedDirection.update(inputDirection);
  expectedDirection[2][2] = 1.0;
  ExpectMatrixNear(direction, expectedDirection);
}

TEST(ExtractImageFilter, OutputGeometryMatchesComputeExtractedImageGeometry)
{
  using InputImageType = itk::Image<short, 4>;
  using OutputImageType = itk::Image<short, 3>;

  auto                           inputImage = InputImageType::New();
  const InputImageType::SizeType inputSize{ { 3, 4, 5, 6 } };
  inputImage->SetRegions(InputImageType::RegionType(inputSize));
  const InputImageType::SpacingType spacing{ { 1.0, 2.0, 3.0, 4.0 } };
  inputImage->SetSpacing(spacing);
  const InputImageType::PointType origin{ { 10.0, 20.0, 30.0, 40.0 } };
  inputImage->SetOrigin(origin);
  const vnl_matrix<double> inputDirection = MakeInputDirection();
  inputImage->SetDirection(InputImageType::DirectionType(inputDirection));
  inputImage->Allocate(true);

  // Extract a 3D image by removing the second axis
  InputImageType::RegionType extractionRegion(inputSize);
  extractionRegion.SetIndex(1, 2);
  extractionRegion.SetSize(1, 0);
  auto filter = itk::ExtractImageFilter<InputImageType, OutputImageType>::New();
  filter->SetInput(inputImage);
  filter->SetExtractionRegion(extractionRegion);
  filter->SetDirectionCollapseToSubmatrix();
  filter->UpdateOutputInformation();
  const OutputImageType * output = filter->GetOutput();

  EXPECT_EQ(output->GetSpacing(), (OutputImageType::SpacingType{ { 1.0, 3.0, 4.0 } }));
  EXPECT_EQ(output->GetOrigin(), (OutputImageType::PointType{ { 10.0, 30.0, 40.0 } }));
  vnl_matrix<double> expectedDirection(3, 3);
  const unsigned int keptAxes[3] = { 0, 2, 3 };
  for (unsigned int r = 0; r < 3; ++r)
  {
    for (unsigned int c = 0; c < 3; ++c)
    {
      expectedDirection[r][c] = inputDirection[keptAxes[r]][keptAxes[c]];
    }
  }
  ExpectMatrixNear(output->GetDirection().GetVnlMatrix().as_matrix(), expectedDirection);
}
