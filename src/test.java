import java.util.*;
import java.io.*;
import java.util.stream.IntStream;

import static java.lang.Math.abs;
import static java.lang.Math.max;

//General Java Practices Followed
//https://blog.jetbrains.com/idea/2024/02/java-best-practices/

public class test {

    private static int numPoints = 0;
    private static int dimensionality = 0;
    //A List to hold all data points from the file
    private static final ArrayList<Data_Point> dataPoints = new ArrayList<>();
    //Hashmap holds k clusters, the key is the cluster center,
    // The value, an arraylist of the data points in the cluster
    private static final HashMap<Data_Point, ArrayList<Data_Point>> clusters = new HashMap<>();
    public static List<Integer> excluded = new ArrayList<>();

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

        //Calculate normalized Data point Attributes
        normalizeAtts();

        //Create output file name
        //String out_File =  fileName.replace("phase1_data_sets/", "../data/phase3_results/")
        //                           .replace(".txt", "_results.txt");
        //Possible check to make sure file does not exist could be implemented

        //Phase 3 Results
        //To be changed
        final int[] runCounter = {1};
        //Randomly selects K initial cluster centers
        for (int i1 = 0; i1 < numRuns; i1++) {
            //Randomly selects K initial cluster centers
            ArrayList<Data_Point> ini_clu_cent = uni_rand_sel(numClusters);
            ArrayList<Double> SSEs_of_run = K_Means(ini_clu_cent, maxIterations, convergenceThresh, numClusters);
            //outputData_P2_Run(SSEs_of_run, runCounter[0], out_File, fileWriter);
            print_PhaseTwo_Run(SSEs_of_run, runCounter[0]);
            //System.out.println("SW(" + (numClusters) + ") = " + silhouette());
            //System.out.println("CH(" + (numClusters) + ") = " + Cal_Hara(SSEs_of_run.getLast(), numClusters));
            System.out.println("Rand Index: " + rand_ind());
            System.out.println("Jaccard Index: " + jaccard_ind());
            runCounter[0]++;
        }
    }

    private static void read_File(String fileName) {
        //Open and Test Data File given in argument
        try (Scanner fileReader = new Scanner(new File(fileName))){
            //Getting each point from File done here
            //First Line data stored
            numPoints = fileReader.nextInt();

            int features = fileReader.nextInt();
            dimensionality = features - 1;

            //New Variable
            int num_trueClust = fileReader.nextInt();
            fileReader.nextLine();

            //Stream to get and store each point
            IntStream.range(0, numPoints).mapToObj(i -> fileReader.nextLine()).map(line -> line.trim().split("\\s+")).forEach(sepAts -> {
                Data_Point point = new Data_Point(dimensionality);
                point.setAts(sepAts);
                dataPoints.add(point);
            });
        } catch (FileNotFoundException e){
            System.out.println("File not found");
            System.exit(1);
        }
        //Finishes File Reading
        exc_noness_atts();

    }

    //Some columns contain identical attributes
    //Causing min=max, which results in dividing by 0
    private static void exc_noness_atts(){
        for (int i = 0; i < dimensionality; i++) {
            boolean const_flag = true;
            double first_att = dataPoints.getFirst().getAts()[i];
            for (Data_Point point : dataPoints) {
                //If one attribute is not equal, all is good
                if(!point.getAts()[i].equals(first_att)) {
                    const_flag = false;
                    break;
                }
            }
            if(const_flag) {
                excluded.add(i);
            }
        }
    }

    /* K-Means Algorithm
    Purpose: To assign data points to a cluster and minimize SSE for each
    Input: ini_clu_cent - A list of the initial cluster centers
           maxIterations - The number of iterations/times the algo will run to minimize SSE
           convergenceThresh - Stops algo when SSE +- change is less than this threshold
    Output: The list of SSEs for each iteration to be output
    */
    private static ArrayList<Double> K_Means(ArrayList<Data_Point> ini_clu_cent, int maxIterations, double convergenceThresh, int numClusters) {
        //I SSEs for each iteration in a K-means run
        ArrayList<Double> SSEs = new ArrayList<>();
        //ArrayList<Data_Point> curr_clu_cent = ini_clu_cent;
        //Create empty list of centers for new initialization
        ArrayList<Data_Point> curr_clu_cent = new ArrayList<>();

        for (int iteration = 0; iteration < maxIterations; iteration++) {
            double sse = 0;

            //Clear as new clusters are created for new centroids calculated during each iteration
            clusters.clear();

            //Step 1: Chose Centers
            //Add initial cluster centers and initialize Arraylists in each key value pair
            //curr_clu_cent.forEach(center -> clusters.put(center, new ArrayList<>()));
            //***New Step 1: Randomly Assign each data point to a centroid, so no choosing a center initially***

            //Step 2 -  4: Assign each point to the closest centroid (Done)
            //Done via the closest Squared Euclidean Distance
            if (iteration == 0){
                //Run initial uniformly random assignment of data points to a cluster
                assign_ini_Cluster(numClusters);
                curr_clu_cent = update_Centroids();
                sse = calc_ini_sse(curr_clu_cent);
            }
            else {
                //After first iteration, clusters are assigned as before (Previous Steps 1 and 2)
                curr_clu_cent.forEach(center -> clusters.put(center, new ArrayList<>()));
                sse = assign_Cluster_and_SSE(curr_clu_cent, sse);
            }

            //Checks with SSE
            SSEs.add(sse);
            if (iteration > 0 && abs(sse - SSEs.get(SSEs.size() - 2)) < convergenceThresh)
                return SSEs;

            //Step 5: Update Centroid based on assigned point
            //Update Actual stored clusters and centers for next iteration
            curr_clu_cent = update_Centroids();
        }
        return SSEs;
    }

    /* K-Means Algorithm Cluster Assignment Helper
    Purpose: To assign data points to a cluster and calculate SSE
    Input: curr_clu_cent - A list of the current cluster centers
           sse - holds the sse value s
    Output: The sse for the clusters
    */
    private static double assign_Cluster_and_SSE(ArrayList<Data_Point> curr_clu_cent, double sse){
        //Step 2: Assign each point to the closest centroid (Done)
        //Done via the closest Squared Euclidean Distance
        for (Data_Point dataPoint : dataPoints) {
            //Calculate the E-Dist from each point to each cluster center
            //Holds least value, set to max to allow first value to be entered
            double least_eucl_dist = Double.MAX_VALUE;
            Data_Point closest_center = null;

            //Tests distance between dataPoint and each center
            for (Data_Point center : curr_clu_cent) {
                //Calculate distance between current point (using new method for normalized atts)
                //And current center being tested
                double sqr_eucl_dist = dataPoint.calc_sqr_eucl_dist_norm(center);

                //Checks if it is the shortest distance across all centers
                if (sqr_eucl_dist < least_eucl_dist) {
                    //Reset min distance to check next center
                    least_eucl_dist = sqr_eucl_dist;
                    //What we are looking for
                    closest_center = center;
                }
            }

            //Step 3: Add data point to corresponding cluster
            //Now to add to cluster of center found above
            clusters.get(closest_center).add(dataPoint);
            //Stored data about center for SSE calculations
            dataPoint.set_L2_dist_N_cent(least_eucl_dist, closest_center);
            //Step  4: Calculate Current SSE
            sse += least_eucl_dist;
        }
        return sse;
    }

    //Function to get the initial sse for Random Cluster Assigning
    //Would be more expensive to take out of function above and loop though again
    private static double calc_ini_sse(ArrayList<Data_Point> ini_centroids){
        double ini_sse = 0;
        int cent_index = 0;

        for (Map.Entry<Data_Point, ArrayList<Data_Point>> entry : clusters.entrySet()) {
            //Get array list of data points in cluster
            Data_Point center = entry.getKey();
            ArrayList<Data_Point> cluster = entry.getValue();

            Data_Point curr_oid = ini_centroids.get(cent_index);

            for(Data_Point point : cluster){
                double sqr_eucl_dist = point.calc_sqr_eucl_dist_norm(curr_oid);
                ini_sse += sqr_eucl_dist;
                point.set_L2_dist_N_cent(sqr_eucl_dist, curr_oid);
            }
            cent_index++;
        }
        return ini_sse;
    }

    //***Phase 1 Helper Functions***
    /*Uniformly Randomly Selected Cluster Centers
    Purpose: To uniformly and randomly select k initial cluster centers
    Input: NumClusters: k clusters selected by user from main/command-line
    Output: a list of Data_Point objects that hold the selected centers
    */
    private static ArrayList<Data_Point> uni_rand_sel(int numClusters) {
        //List to be returned that contains selected centers
        //An array is okay here as we know the size we want to use
        ArrayList<Data_Point> ini_clu_cent = new ArrayList<>();

        Random random = new Random();

        //For loop to get a center for K clusters
        IntStream.range(0, numClusters).forEach(i -> {
            //Create a random integer from 0 - # points in set
            //Use Integer as an index to the arraylist of points
            int rand_Index = random.nextInt(dataPoints.size());
            //Uniformly random as index is random and selected from all possible points via index
            Data_Point chose_point = dataPoints.get(rand_Index);
            ini_clu_cent.add(chose_point);
        });
        return ini_clu_cent;
    }

    //***Phase 2 Helper Functions***
    /* K-Means Algorithm Cluster Updater Helper
    Purpose: To update the cluster centers for next iteration
    Input: Iteration: Used at the end to get initial sse for new initialization
    Output: An arraylists of the new centroids
    */
    private static ArrayList<Data_Point> update_Centroids(){
        ArrayList<Data_Point> new_clu_cent = new ArrayList<>();
        //Loops accesses each k cluster in Hashmap

        for(Map.Entry<Data_Point, ArrayList<Data_Point>> entry : clusters.entrySet()) {
            //Get array list of data points in cluster
            Data_Point old_center = entry.getKey();
            ArrayList<Data_Point> cluster = entry.getValue();

            if (cluster.isEmpty()) {
                // If cluster is empty, keep the old centroid for the new cluster centers
                new_clu_cent.add(old_center);
            }
            else {
                //Hold mean attributes of mean point (parsed later)
                String[] new_ats = new String[dimensionality];

                //Inner loop accesses each data point in arraylist of current cluster
                //Traverses each d attribute of Data_Point
                IntStream.range(0, dimensionality).forEach(d -> {
                    if (excluded.contains(d))
                        new_ats[d] = String.valueOf(old_center.getAts()[d]);
                    else {
                        //For each attribute, the sum of the corresponding attributes from all the clusters points are summed
                        //Using normalized attributes
                        double sum = cluster.stream().mapToDouble(point -> point.getNorm_atts()[d]).sum();
                        //The new attribute is created via the mean of that sum (to be parsed)
                        new_ats[d] = "" + (sum / cluster.size());
                    }
                });

                //Creates new center object and set attributes
                Data_Point mean_point = new Data_Point(dimensionality);
                //Old attribute setter
                //mean_point.setAts(new_ats);
                //Normalized attribute setter instead
                mean_point.setNormAts(new_ats);

                //Adds new centers to temps to be filled in next iteration
                new_clu_cent.add(mean_point);
            }
        }
        return new_clu_cent;
    }


    //***Phase 3 Helper Functions***
     /* K-Means Algorithm Initial Cluster Assignment Helper (Uniform Random Partition)
    Purpose: To assign data points to a cluster uniformly at random for initial run
    Input: N/A
    Output: N/A
    */
    private static Double[][] find_minMax_atts(){
        //Initializations of needed variables
        Double[][] minMax_atts = new Double[2][dimensionality];
        Double[] min_atts = new Double[dimensionality];
        Double[] max_atts = new Double[dimensionality];
        //Unlikely, but returns 0 if arraylist is empty
        if(dataPoints.isEmpty()){
            return new Double[2][0];
        }

        //Initialize arrays with first Data_Points attributes as to not be null
        for (int i = 0; i < dimensionality; i++) {
            min_atts[i] = dataPoints.getFirst().getAts()[i];
            max_atts[i] = dataPoints.getFirst().getAts()[i];
        }

        //Iterate through all Data Points
        for (Data_Point dataPoint : dataPoints) {
            //Iterate through each Data Points' Attribute[i] (By column)
            for(int i = 0; i < dimensionality; i++) {
                //Keeps or changes the min/max value currently stored vs dataPoint att
                min_atts[i] = Math.min(min_atts[i], dataPoint.getAts()[i]);
                max_atts[i] = Math.max(max_atts[i], dataPoint.getAts()[i]);
            }
        }

        //Store in 2D array to return
        minMax_atts[0] = min_atts;
        minMax_atts[1] = max_atts;

        return minMax_atts;
    }

    /* Setter for normalized attributes
    Purpose: To set normalized attributes for each data set for initial normalization
    Input: N/A
    Output: N/A
    */
    private static void normalizeAtts(){
        Double[][] miniMax_Atts = find_minMax_atts();
        Double[] mini_Atts = miniMax_Atts[0];
        Double[] max_Atts = miniMax_Atts[1];

        for(Data_Point dataPoint : dataPoints){
            dataPoint.calc_norm_atts(mini_Atts, max_Atts);
        }
    }

    /* Uniform Random Partition Function
    Purpose: To randomly assign each data point to an initial cluster before finding centroid
    Input: Number of clusters
    Output: N/A
    */
    private static void assign_ini_Cluster(int numClusters) {
        clusters.clear();
        Random random = new Random();
        Data_Point[] placeH_keys = new Data_Point[numClusters];

        //Create c clusters with empty centers
        for(int i = 0; i < numClusters; i++) {
            Data_Point placeHolder = new Data_Point(dimensionality);
            clusters.put(placeHolder, new ArrayList<>());
            placeH_keys[i] = placeHolder;
        }

        //To get random index of cluster center, keys are put into Arraylist to index from
        for (Data_Point point : dataPoints) {
            //Get random index for array list
            int rand_Clust_index = random.nextInt(numClusters);
            //Get key from arraylist based on rand index
            Data_Point clust_key = placeH_keys[rand_Clust_index];
            //Add current point to array list of specified key above
            clusters.get(clust_key).add(point);
        }

        // Check for empty clusters
        for (Map.Entry<Data_Point, ArrayList<Data_Point>> entry : clusters.entrySet()) {
            if (entry.getValue().isEmpty()) {
                System.out.println("Error: Empty cluster detected!");
            }
        }
    }

    //***Phase 4 Helper Functions***
    private static double silhouette()
    {
        //Holds all Si values to be averaged
        double SC_Pre = 0.0;
        //Go through every point in the map to calculate Si
        for(Map.Entry<Data_Point, ArrayList<Data_Point>> entry : clusters.entrySet()) {
            ArrayList<Data_Point> curr_Cluster = entry.getValue();
            for(Data_Point point : curr_Cluster) {
                //Calculate u of closest cluster
                double u_MinO = Double.MAX_VALUE;

                //First find the closest cluster (Via the smallest u)
                double min_euc_dist = Double.MAX_VALUE;
                ArrayList<Data_Point> clos_cluster = new ArrayList<>();
                //Iterate through all clusters to calculate distance for outside cluster
                for(Map.Entry<Data_Point, ArrayList<Data_Point>> entry2 : clusters.entrySet()) {
                    if (entry.getKey() != entry2.getKey()) {
                        Data_Point centroid = entry2.getKey();
                        double total_euc_dist = 0.0;

                        //Sum the distances from all points in second cluster
                        for (Data_Point point1: entry2.getValue())
                            total_euc_dist += point.calc_sqr_eucl_dist_norm(point1);

                        //Take average of said value
                        //Will be u if it's the smallest value, as it will be the closest cluster
                        double avg_dist = total_euc_dist / entry2.getValue().size();

                        //Set to u if smaller
                        u_MinO = Math.min(u_MinO, avg_dist);
                    }
                }

                //Calculate u of current cluster
                double u_in = 0.0;
                for (Data_Point pointP : curr_Cluster) {
                    if (point != pointP)
                        u_in += point.calc_sqr_eucl_dist_norm(pointP);
                }
                u_in /= (curr_Cluster.size() - 1);

                //Calculation of Si for point
                double Si = (u_MinO - u_in)/max(u_in, u_MinO);

                //Add Si to SC total
                SC_Pre += Si;
            }
        }

        //Return mean of all Sis'
        return SC_Pre / numPoints;
    }


    private static double Cal_Hara(double sse, int numClusters)
    {
        //CH = (tr_B/(k-1)) / (tr_W/(n-k))
        //Between Cluster Trace Calculation
        double tr_Btwn = 0.0;
        Data_Point TheCentroid = calc_overall_cent();

        //Which is the weighted mean distance from overall centroid
        //to each cluster's centroid
        for(Map.Entry<Data_Point, ArrayList<Data_Point>> entry : clusters.entrySet()) {
            Data_Point centroid = entry.getKey();

            //Weighted sum by all points in cluster
            double n_points = entry.getValue().size();
            tr_Btwn += n_points * centroid.calc_sqr_eucl_dist_norm(TheCentroid);
        }

        //Numerator Calculation
        double numer = tr_Btwn / (numClusters - 1);

        //Within Cluster Trace is SSE
        //Denominator Calculation
        double denom = sse / (numPoints - numClusters);

        //Returns value of CH
        return numer / denom;
    }

    private static Data_Point calc_overall_cent(){
        Data_Point centroid = new Data_Point(dimensionality);
        double[] att_sums = new double[dimensionality];

        //Sum up all points atts into new atts list
        for(Data_Point point : dataPoints) {
            for(int i = 0; i < dimensionality; i++) {
                att_sums[i] += point.getNorm_atts()[i];
            }
        }

        //Average each attribute and assign to new centroid
        String[] atts = new String[dimensionality];
        for (int i = 0; i < dimensionality; i++) {
            att_sums[i] /= numPoints;
            //Concatenate with space and place in string list for setNormAts()
            atts[i] = att_sums[i] + " ";
        }
        centroid.setNormAts(atts);

        return centroid;
    }

    //Phase 5 Helper Functions
    private static double[] calc_pairwise_meas(){
        double TP = 0.0;
        double FP = 0.0;
        double TN = 0.0;
        double FN = 0.0;

        //Check Unique Pairs of All Points
        for(int i = 0; i < numPoints; i++) {
            //Iterate though each point for each point
            for(int j = i + 1; j < numPoints; j++) {
                Data_Point point_i = dataPoints.get(i);
                Data_Point point_j = dataPoints.get(j);

                //Check Ground Truth Condition
                //Whether their truth label is the same
                //Aka their partition is the same or not
                boolean sameTruthPart = (point_i.getTruth_label() == point_j.getTruth_label());

                //Check Cluster Condition
                //Whether they are in the same cluster or not
                boolean sameClust = (point_i.get_home_cent() == point_j.get_home_cent());

                //Check the Relationship between the two points
                if(sameTruthPart && sameClust)
                    TP++;
                else if (!sameTruthPart && sameClust)
                    FP++;
                else if (sameTruthPart && !sameClust)
                    FN++;
                else if (!sameTruthPart && !sameClust)
                    TN++;
            }
        }

        //Calculate total number of pairs
        double totalPairs = (double) (numPoints * (numPoints - 1)) / 2;

        double[] values = new double[5];
        values[0] = TP;
        values[1] = FP;
        values[2] = FN;
        values[3] = TN;
        values[4] = totalPairs;

        return values;
    }

    private static double  rand_ind(){
        //Rand = (TP + TN) / N
        double[] values = calc_pairwise_meas();
        double TP = values[0];
        double TN = values[3];
        double totalPairs = values[4];

        return (TP + TN) / totalPairs;
    }

    private static double jaccard_ind(){
        //Jaccard = TP / (TP + FN + FP)
        double[] values = calc_pairwise_meas();
        double TP = values[0];
        double FN = values[2];
        double FP = values[1];

        return TP / (TP + FN + FP);
    }


    //Prints each run's iteration's SSEs
    private static void print_PhaseTwo_Run(ArrayList<Double> SSEs_of_run, int cur_Run) {
        System.out.println("Run " + cur_Run + "\n_____");
        int bound = SSEs_of_run.size();
        for (int i = 0; i < bound; i++) {
            String s = "Iteration " + i + ": SSE = " + SSEs_of_run.get(i);
            System.out.println(s);
        }
    }

}
//Previous Phase code (outputs)
    /* Phase 1 Code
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
    private static void print_PhaseOne(Data_Point[] ini_clu_cent) {
        for (Data_Point dataPoint : ini_clu_cent) {
            //Prints the list of attributes for point i
            dataPoint.printAts();
            //Skip to new line for next point
            System.out.println(" ");
        }
    }


    private static void outputData_P2_Run(ArrayList<Double> SSEs_of_run, Object cur_Run, String out_File, FileWriter fileWriter ) {
        try{
            fileWriter.write("Run " + cur_Run + "\n_____\n");
            for (int i = 0; i < SSEs_of_run.size(); i++) {
                String s = "Iteration " + (i + 1) + ": SSE = " + SSEs_of_run.get(i);
                fileWriter.write(s);
                fileWriter.write("\n");
            }
            fileWriter.write("\n");
        } catch (IOException e) {
            System.out.println("Error writing to file");
        }
    }
*/

     /*Phase 1 Results
        //Output data to file
        outputData(ini_clu_cent, out_File);
        //Returns said clusters from list
        print_PhaseOne(ini_clu_cent);
        */

//Phase 2 Results
//Stream to print results to command-line and file
        /*
        final int[] runCounter = {1};
        try (FileWriter fileWriter = new FileWriter(out_File)){

            IntStream.range(0, numRuns).mapToObj(i -> {
            //Randomly selects K initial cluster centers
            ArrayList<Data_Point> ini_clu_cent = uni_rand_sel(numClusters);
            return K_Means(ini_clu_cent, maxIterations, convergenceThresh, numClusters);
        }).forEach((SSEs_of_run) -> {
            //outputData_P2_Run(SSEs_of_run, runCounter[0], out_File, fileWriter);
            print_PhaseTwo_Run(SSEs_of_run, runCounter[0]);
            runCounter[0]++;
        });
        } catch (IOException e) {
            System.out.println("Error writing to file");
        }

         */



