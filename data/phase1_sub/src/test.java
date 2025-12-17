import java.util.*;
import java.io.*;

public class test {

    //A List to hold all data points from the file
    public static ArrayList<Data_Point> dataPoints = new ArrayList<>();

    //All tested with "file 100 0.000001 100" per instruction doc
    public static void main(String[] args) {
        //This and check could be in constructor,
        //Though the arguments come though main
        //Store command lime arguments in reasonable variable
        String fileName = args[0];
        int numClusters = Integer.parseInt(args[1]);
        int maxIterations = Integer.parseInt(args[2]);
        double convergenceThresh = Double.parseDouble(args[3]);
        int numRuns = Integer.parseInt(args[4]);

        //Simple checks for positives/non-negatives of each
        if (numClusters <= 1 || maxIterations <= 0 || convergenceThresh < 0 || numRuns <= 0) {
            System.out.println("Error: invalid arguments");
            System.exit(1);
        }

        //Reads the file and stores each point and its attributes
        //In an ArrayList of the Data_Point class
        read_File(fileName);

        //Following collects K initial cluster centers
        Data_Point[] ini_clu_cent = uni_rand_sel(numClusters);

        //Create output file name
        String out_File =  fileName.replace("phase1_data_sets/", "../data/phase1_results/")
                                   .replace(".txt", "_results.txt");

        System.out.println(out_File);
        //Output data to file
        outputData(ini_clu_cent, out_File);
        //Returns said clusters from list
        for (int i = 0; i < numClusters; i++) {
            //Prints the list of attributes for point i
            ini_clu_cent[i].printAts();
            //Skip to new line for next point
            System.out.println(" ");
        }
    }

    private static void read_File(String fileName) {
        //Open and Test Data File given in argument
        try (Scanner fileReader = new Scanner(new File(fileName))){
            //Getting each point from File done here
            //First Line data stored
            int numPoints = fileReader.nextInt();
            int pointDimension = fileReader.nextInt();
            fileReader.nextLine();

            //Gets Each Data Point (Based of number of Points)
            //And Store each attribute of each point (Based on the points' dimensionality)
            for(int i = 0; i < numPoints; i++) {
                //Store line temporarily to read and parse
                String line = fileReader.nextLine();
                //Separate attributes from string into array of strings
                String[] sepAts = line.split(" ");
                //Create and store each attribute of the current point
                Data_Point point = new Data_Point(pointDimension);
                point.setAts(sepAts);
                //Store with other points in ArrayList
                dataPoints.add(point);
            }
        } catch (FileNotFoundException e){
            System.out.println("File not found");
            System.exit(1);
        }
        //Finishes File Reading
    }

    private static void outputData(Data_Point[] dataPoints, String out_file) {
        try(FileWriter fileWriter = new FileWriter(out_file)){
            //Goes through each cluster center found before
            for(Data_Point point : dataPoints){
                //Puts each attribute in list to write
                double[] atts = point.getAts();
                //Write each attribute to file
                for (double att : atts) {
                    fileWriter.write(att + " ");
                }
                fileWriter.write("\n");
            }
        }catch (IOException e){
            System.out.println("Error writing to file");
        }
    }

    private static Data_Point[] uni_rand_sel(int numClusters) {
       //List to be returned that contains selected centers
        Data_Point[] ini_clu_cent = new Data_Point[numClusters];

        //For loop to get a center for K clusters
        for(int i = 0; i < numClusters; i++) {
            //Create a random integer from 0 - # points in set
            int rand_Index = (int) (Math.random() * dataPoints.size() - 1);

            //Use Integer as an index to the arraylist of points
            //Uniformly random as index is random and selected from all possible points via index
            Data_Point chose_point = dataPoints.get(rand_Index);

            //Add to list of initial centers
            ini_clu_cent[i] = chose_point;
        }
        return ini_clu_cent;
    }
}

